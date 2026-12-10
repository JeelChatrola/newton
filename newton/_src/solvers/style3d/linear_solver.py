# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from typing import Any

import warp as wp

_DOT_BLOCK_SIZE = 256


@wp.kernel
def _dot_blocks(a: wp.array[wp.vec3], b: wp.array[wp.vec3], sums: wp.array[float]):
    block, lane = wp.tid()
    i = block * wp.block_dim() + lane
    value = float(0.0)
    if i < a.shape[0]:
        value = wp.dot(a[i], b[i])
    wp.tile_store(sums, wp.tile_sum(wp.tile(value)), offset=block)


@wp.kernel
def _sum_dot_blocks(sums: wp.array[float], out: wp.array[float]):
    _, lane = wp.tid()
    value = float(0.0)
    for i in range(lane, sums.shape[0], wp.block_dim()):
        value += sums[i]
    wp.tile_store(out, wp.tile_sum(wp.tile(value)))


@wp.struct
class NonZeroEntry:
    """Represents a non-zero entry in a sparse matrix.
    This structure stores the column index and corresponding value in a packed format, which provides
    better cache locality for sequential access patterns.
    """

    column_index: int
    value: float


@wp.struct
class SparseMatrixELL:
    """Represents a sparse matrix in ELLPACK (ELL) format."""

    num_nz: wp.array[int]  # Non-zeros count per column
    nz_ell: wp.array2d[NonZeroEntry]  # Padded ELL storage [row-major, fixed-height]


@wp.func
def ell_mat_vec_mul(
    num_nz: wp.array[int],
    nz_ell: wp.array2d[NonZeroEntry],
    x: wp.array[wp.vec3],
    tid: int,
):
    Mx = wp.vec3(0.0)
    for k in range(num_nz[tid]):
        nz_entry = nz_ell[k, tid]
        Mx += x[nz_entry.column_index] * nz_entry.value
    return Mx


@wp.kernel
def eval_residual_kernel(
    A_off_diag: SparseMatrixELL,
    A_diag: wp.array[Any],
    x: wp.array[wp.vec3],
    b: wp.array[wp.vec3],
    # outputs
    r: wp.array[wp.vec3],
):
    tid = wp.tid()
    Ax = A_diag[tid] * x[tid]
    Ax += ell_mat_vec_mul(A_off_diag.num_nz, A_off_diag.nz_ell, x, tid)
    r[tid] = b[tid] - Ax


# Forward-declare instances of the generic kernel to support graph capture on CUDA <12.3 drivers
wp.overload(eval_residual_kernel, {"A_diag": wp.array[wp.float32]})
wp.overload(eval_residual_kernel, {"A_diag": wp.array[wp.mat33]})


@wp.kernel
def eval_residual_kernel_with_additional_Ax(
    A_off_diag: SparseMatrixELL,
    A_diag: wp.array[Any],
    x: wp.array[wp.vec3],
    b: wp.array[wp.vec3],
    additional_Ax: wp.array[wp.vec3],
    # outputs
    r: wp.array[wp.vec3],
):
    tid = wp.tid()
    Ax = A_diag[tid] * x[tid] + additional_Ax[tid]
    Ax += ell_mat_vec_mul(A_off_diag.num_nz, A_off_diag.nz_ell, x, tid)
    r[tid] = b[tid] - Ax


# Forward-declare instances of the generic kernel to support graph capture on CUDA <12.3 drivers
wp.overload(eval_residual_kernel_with_additional_Ax, {"A_diag": wp.array[wp.float32]})
wp.overload(eval_residual_kernel_with_additional_Ax, {"A_diag": wp.array[wp.mat33]})


@wp.kernel
def array_mul_kernel(
    a: wp.array[Any],
    b: wp.array[wp.vec3],
    # outputs
    out: wp.array[wp.vec3],
):
    tid = wp.tid()
    out[tid] = a[tid] * b[tid]


# Forward-declare instances of the generic kernel to support graph capture on CUDA <12.3 drivers
_array_mul_kernels = {dtype: wp.overload(array_mul_kernel, {"a": wp.array[dtype]}) for dtype in (wp.float32, wp.mat33)}


@wp.kernel
def ell_mat_vec_mul_kernel(
    M_off_diag: SparseMatrixELL,
    M_diag: wp.array[Any],
    x: wp.array[wp.vec3],
    # outputs
    Mx: wp.array[wp.vec3],
):
    tid = wp.tid()
    Mx[tid] = (M_diag[tid] * x[tid]) + ell_mat_vec_mul(M_off_diag.num_nz, M_off_diag.nz_ell, x, tid)


# Forward-declare instances of the generic kernel to support graph capture on CUDA <12.3 drivers
_ell_kernels = {
    dtype: wp.overload(ell_mat_vec_mul_kernel, {"M_diag": wp.array[dtype]}) for dtype in (wp.float32, wp.mat33)
}


@wp.kernel
def ell_mat_vec_mul_add_kernel(
    M_non_diag: SparseMatrixELL,
    M_diag: wp.array[Any],
    x: wp.array[wp.vec3],
    additional_Mx: wp.array[wp.vec3],
    # outputs
    Mx: wp.array[wp.vec3],
):
    tid = wp.tid()
    result = (M_diag[tid] * x[tid]) + additional_Mx[tid]
    result += ell_mat_vec_mul(M_non_diag.num_nz, M_non_diag.nz_ell, x, tid)
    Mx[tid] = result


# Forward-declare instances of the generic kernel to support graph capture on CUDA <12.3 drivers
_ell_add_kernels = {
    dtype: wp.overload(ell_mat_vec_mul_add_kernel, {"M_diag": wp.array[dtype]}) for dtype in (wp.float32, wp.mat33)
}


@wp.func
def _cg_ratio(num: float, denom: float):
    if wp.abs(denom) > 1.0e-30 and not wp.isnan(denom) and not wp.isnan(num):
        return num / denom
    return float(0.0)


@wp.func
def _accumulate_inner(value: float, a: wp.vec3, b: wp.vec3):
    # Match the component order of Warp's CPU array_inner reduction.
    for axis in range(3):
        value += a[axis] * b[axis]
    return value


@wp.kernel(module="unique", enable_backward=False)
def _cpu_cg_direction(
    iteration: int,
    inv_M: wp.array[Any],
    r: wp.array[wp.vec3],
    z: wp.array[wp.vec3],
    rTz: wp.array[float],
    p: wp.array[wp.vec3],
):
    rz = float(0.0)
    for i in range(r.shape[0]):
        ri = r[i]
        zi = inv_M[i] * ri
        z[i] = zi
        rz = _accumulate_inner(rz, ri, zi)
    rTz[iteration] = rz
    if iteration == 0:
        for i in range(r.shape[0]):
            p[i] = z[i]
    else:
        beta = _cg_ratio(rz, rTz[iteration - 1])
        for i in range(r.shape[0]):
            p[i] = z[i] + beta * p[i]


@wp.func
def _cpu_ell_packet_product(
    counts: wp.array[int],
    entries: wp.array2d[NonZeroEntry],
    diagonal: wp.array[Any],
    extra: wp.array[wp.vec3],
    p: wp.array[wp.vec3],
    Ap: wp.array[wp.vec3],
    pTAp: wp.array[float],
    iteration: int,
) -> bool:
    return False


@wp.func_native(
    """
    int n = p.shape[0];
    if (counts.strides[0] != sizeof(int) || entries.shape[1] != n ||
        entries.strides[0] != n * sizeof(*entries.data) || entries.strides[1] != sizeof(*entries.data) ||
        diagonal.strides[0] != sizeof(float) || p.strides[0] != sizeof(wp::vec3) ||
        Ap.strides[0] != sizeof(wp::vec3) || (extra.data && extra.strides[0] != sizeof(wp::vec3)))
        return false;

    // Packet lanes read other rows of p. Keep serial store order if Ap overlaps an input.
    const wp::uint64 begin = reinterpret_cast<wp::uint64>(Ap.data);
    const wp::uint64 end = begin + n * sizeof(wp::vec3);
    auto overlaps = [begin, end](const void* ptr, size_t bytes) {
        const wp::uint64 addr = reinterpret_cast<wp::uint64>(ptr);
        return ptr && addr < end && begin < addr + bytes;
    };
    if (overlaps(p.data, n * sizeof(wp::vec3)) || overlaps(extra.data, n * sizeof(wp::vec3)) ||
        overlaps(diagonal.data, n * sizeof(float)) || overlaps(counts.data, n * sizeof(int)) ||
        overlaps(entries.data, entries.shape[0] * entries.strides[0]))
        return false;

    float dot = 0.0f;
    constexpr int width = 4;
    for (int i = 0; i < n; i += width) {
        wp::vec3 sums[width] = {};
        const int live = wp::min(width, n - i);
        int common = counts.data[i];
        for (int lane = 1; lane < live; ++lane)
            common = wp::min(common, counts.data[i + lane]);
        common = wp::max(0, common);

        // Adjacent ELL rows share contiguous coefficient loads in each slot.
        for (int k = 0; k < common; ++k) {
            for (int lane = 0; lane < live; ++lane) {
                const auto& entry = entries.data[k * n + i + lane];
                sums[lane] = wp::add(sums[lane], wp::mul(p.data[entry.column_index], entry.value));
            }
        }
        for (int lane = 0; lane < live; ++lane) {
            const int row = i + lane;
            for (int k = common; k < counts.data[row]; ++k) {
                const auto& entry = entries.data[k * n + row];
                sums[lane] = wp::add(sums[lane], wp::mul(p.data[entry.column_index], entry.value));
            }
            const auto pi = p.data[row];
            auto product = wp::mul(diagonal.data[row], pi);
            if (extra.data)
                product = wp::add(product, extra.data[row]);
            product = wp::add(product, sums[lane]);
            Ap.data[row] = product;
            for (int axis = 0; axis < 3; ++axis)
                dot = wp::add(dot, wp::mul(pi[axis], product[axis]));
        }
    }
    wp::index(pTAp, iteration) = dot;
    return true;
    """
)
def _cpu_ell_packet_product(
    counts: wp.array[int],
    entries: wp.array2d[NonZeroEntry],
    diagonal: wp.array[float],
    extra: wp.array[wp.vec3],
    p: wp.array[wp.vec3],
    Ap: wp.array[wp.vec3],
    pTAp: wp.array[float],
    iteration: int,
) -> bool: ...


@wp.kernel(module="unique", enable_backward=False)
def _cpu_cg_step(
    iteration: int,
    matrix: SparseMatrixELL,
    diagonal: wp.array[Any],
    additional_Ap: wp.array[wp.vec3],
    p: wp.array[wp.vec3],
    Ap: wp.array[wp.vec3],
    rTz: wp.array[float],
    pTAp: wp.array[float],
    x: wp.array[wp.vec3],
    r: wp.array[wp.vec3],
    use_packets: bool,
):
    used_packet = bool(False)
    if use_packets:
        used_packet = _cpu_ell_packet_product(
            matrix.num_nz, matrix.nz_ell, diagonal, additional_Ap, p, Ap, pTAp, iteration
        )
    if not used_packet:
        pap = float(0.0)
        for i in range(p.shape[0]):
            pi = p[i]
            product = diagonal[i] * pi
            if additional_Ap:
                product += additional_Ap[i]
            product += ell_mat_vec_mul(matrix.num_nz, matrix.nz_ell, p, i)
            Ap[i] = product
            pap = _accumulate_inner(pap, pi, product)
        pTAp[iteration] = pap
    alpha = _cg_ratio(rTz[iteration], pTAp[iteration])
    for i in range(p.shape[0]):
        r[i] = r[i] - alpha * Ap[i]
        x[i] = x[i] + alpha * p[i]


# Resolve common diagonal types once outside the iteration loop.
_cpu_direction_kernels = {
    dtype: wp.overload(_cpu_cg_direction, {"inv_M": wp.array[dtype]}) for dtype in (wp.float32, wp.mat33)
}
_cpu_step_kernels = {
    dtype: wp.overload(_cpu_cg_step, {"diagonal": wp.array[dtype]}) for dtype in (wp.float32, wp.mat33)
}


@wp.kernel
def update_cg_direction_kernel(
    iter: int,
    z: wp.array[wp.vec3],
    rTz: wp.array[float],
    p_prev: wp.array[wp.vec3],
    # outputs
    p: wp.array[wp.vec3],
):
    # p = r + (rz_new / rz_old) * p;
    i = wp.tid()
    new_p = z[i]
    if iter > 0:
        num = rTz[iter]
        denom = rTz[iter - 1]
        beta = _cg_ratio(num, denom)
        new_p += beta * p_prev[i]
    p[i] = new_p


@wp.kernel
def step_cg_kernel(
    iter: int,
    rTz: wp.array[float],
    pTAp: wp.array[float],
    p: wp.array[wp.vec3],
    Ap: wp.array[wp.vec3],
    # outputs
    x: wp.array[wp.vec3],
    r: wp.array[wp.vec3],
):
    i = wp.tid()
    num = rTz[iter]
    denom = pTAp[iter]
    alpha = _cg_ratio(num, denom)
    r[i] = r[i] - alpha * Ap[i]
    x[i] = x[i] + alpha * p[i]


@wp.kernel(module="unique", enable_backward=False)
def _cuda_advance_preconditioned(
    iteration: int,
    rTz: wp.array[float],
    pTAp: wp.array[float],
    p: wp.array[wp.vec3],
    Ap: wp.array[wp.vec3],
    inv_M: wp.array[Any],
    x: wp.array[wp.vec3],
    r: wp.array[wp.vec3],
    z: wp.array[wp.vec3],
):
    i = wp.tid()
    alpha = _cg_ratio(rTz[iteration], pTAp[iteration])
    ri = r[i] - alpha * Ap[i]
    r[i] = ri
    x[i] = x[i] + alpha * p[i]
    z[i] = inv_M[i] * ri


_cuda_advance_kernels = {
    dtype: wp.overload(_cuda_advance_preconditioned, {"inv_M": wp.array[dtype]}) for dtype in (wp.float32, wp.mat33)
}


@wp.kernel
def generate_test_data_kernel(
    dim: int,
    diag_term: float,
    A_off_diag: SparseMatrixELL,
    A_diag: wp.array[Any],
    b: wp.array[wp.vec3],
    x0: wp.array[wp.vec3],
):
    tid = wp.tid()

    t = wp.float32(tid)
    b[tid] = wp.vec3(wp.sin(t * 0.123), wp.cos(t * 0.456), wp.sin(t * 0.789))
    x0[tid] = wp.vec3(wp.cos(t * 0.123), wp.tan(t * 0.456), wp.cos(t * 0.789))

    A_diag[tid] = diag_term

    if tid == 0:
        A_off_diag.num_nz[tid] = 1
        A_off_diag.nz_ell[0, tid].value = -1.0
        A_off_diag.nz_ell[0, tid].column_index = 1
    elif tid == dim - 1:
        A_off_diag.num_nz[tid] = 1
        A_off_diag.nz_ell[0, tid].value = -1.0
        A_off_diag.nz_ell[0, tid].column_index = dim - 2
    else:
        A_off_diag.num_nz[tid] = 2
        A_off_diag.nz_ell[0, tid].value = -1.0
        A_off_diag.nz_ell[0, tid].column_index = tid + 1
        A_off_diag.nz_ell[1, tid].value = -1.0
        A_off_diag.nz_ell[1, tid].column_index = tid - 1


class PcgSolver:
    """A Customized PCG implementation for efficient cloth simulation

    Ref: https://en.wikipedia.org/wiki/Conjugate_gradient_method

    Sparse Matrix Storages:
        Part-1: (static)
            1. Non-diagonals: SparseMatrixELL
            2. Diagonals: wp.array(dtype = mat3x3)
        Part-2: (dynamic)
            1. Preconditioner: wp.array(wp.mat3x3)
            2. Matrix-free Ax: wp.array(dtype = wp.vec3)
            3. Matrix-free diagonals: wp.array(wp.mat3x3)
    """

    def __init__(self, dim: int, device, maxIter: int = 999):
        self.dim = dim  # pre-allocation
        self.device = wp.get_device(device)
        self.maxIter = maxIter
        self.r = wp.array(shape=dim, dtype=wp.vec3, device=device)
        self.z = wp.array(shape=dim, dtype=wp.vec3, device=device)
        self.p = wp.array(shape=dim, dtype=wp.vec3, device=device)
        self.Ap = wp.array(shape=dim, dtype=wp.vec3, device=device)
        self.pTAp = wp.array(shape=maxIter, dtype=float, device=device)
        self.rTz = wp.array(shape=maxIter, dtype=float, device=device)
        self._cuda_iterations = None
        self._cuda_matrix_command = None
        self._dot_partials = None
        if self.device.is_cuda and dim > _DOT_BLOCK_SIZE:
            block_count = (dim + _DOT_BLOCK_SIZE - 1) // _DOT_BLOCK_SIZE
            self._dot_partials = wp.empty(block_count, dtype=float, device=device)

    def dot(self, a: wp.array[wp.vec3], b: wp.array[wp.vec3], out: wp.array[float]) -> None:
        """Compute a PCG inner product without allocating inside CUDA conditional graphs."""
        if self.device.is_cpu:
            wp.utils.array_inner(a, b, out=out)
            return

        sums = out if self._dot_partials is None else self._dot_partials
        block_size = 32 if self.dim <= 32 else _DOT_BLOCK_SIZE
        wp.launch_tiled(
            _dot_blocks,
            dim=sums.size,
            inputs=[a, b],
            outputs=[sums],
            block_dim=block_size,
            device=self.device,
        )
        if self._dot_partials is not None:
            wp.launch_tiled(
                _sum_dot_blocks,
                dim=1,
                inputs=[sums],
                outputs=[out],
                block_dim=_DOT_BLOCK_SIZE,
                device=self.device,
            )

    def _cuda_solve_iterations(self, matrix, diagonal, inv_M, x, iterations, additional_multiplier):
        # Retain the exact native dot products and bind the other kernels to this solve's working arrays.
        # Warp copies scalar arguments into commands, so each iteration has its own direction and update.
        advance = _cuda_advance_kernels[inv_M.dtype]
        key = (
            update_cg_direction_kernel.module.load(self.device, 256),
            advance.module.load(self.device, 256),
            self.dim,
            iterations,
            inv_M,
            x,
            self.r,
            self.z,
            self.p,
            self.Ap,
            self.rTz,
            self.pTAp,
        )
        if self._cuda_iterations is None or self._cuda_iterations[0] != key:

            def bind(kernel, inputs, outputs):
                return wp.launch(
                    kernel, dim=self.dim, inputs=inputs, outputs=outputs, device=self.device, record_cmd=True
                )

            precondition = bind(_array_mul_kernels[inv_M.dtype], [inv_M, self.r], [self.z])
            commands = []
            for i in range(iterations):
                direction = bind(update_cg_direction_kernel, [i, self.z, self.rTz, self.p], [self.p])
                inputs = [i, self.rTz, self.pTAp, self.p, self.Ap]
                if i + 1 == iterations:
                    # Preserve the preconditioned residual from the final iteration.
                    update = bind(step_cg_kernel, inputs, [x, self.r])
                else:
                    update = bind(advance, [*inputs, inv_M], [x, self.r, self.z])
                commands.append((self.rTz[i : i + 1], direction, self.pTAp[i : i + 1], update))
            self._cuda_iterations = key, precondition, commands

        _, precondition, commands = self._cuda_iterations
        precondition.launch()
        for rz, direction, pap, update in commands:
            wp.utils.array_inner(self.r, self.z, out=rz)
            direction.launch()
            product = additional_multiplier(self.p) if additional_multiplier is not None else None
            self._apply_cuda_matrix(matrix, diagonal, product)
            wp.utils.array_inner(self.p, self.Ap, out=pap)
            update.launch()

    def _apply_cuda_matrix(self, matrix, diagonal, additional):
        # Warp packs ELL arrays inside a struct by value. Repack it when its backing storage changes.
        kernel = (_ell_kernels if additional is None else _ell_add_kernels)[diagonal.dtype]
        args = (matrix.num_nz, matrix.nz_ell, diagonal, self.p, additional, self.Ap)
        if not all(type(a) is wp.array or a is None for a in args):
            self.step5_update_Ap(matrix, diagonal, additional)
            return
        executable = kernel.module.load(self.device, 256)
        key = (kernel, executable, self.dim, args)
        previous = self._cuda_matrix_command
        if previous is None or previous[0] != key:
            inputs = [matrix, diagonal, self.p]
            if additional is not None:
                inputs.append(additional)
            command = wp.launch(
                kernel, dim=self.dim, inputs=inputs, outputs=[self.Ap], device=self.device, record_cmd=True
            )
            self._cuda_matrix_command = (key, command)
        self._cuda_matrix_command[1].launch()

    def step1_update_r(
        self,
        A_off_diag: SparseMatrixELL,
        A_diag: wp.array[Any],
        b: wp.array[wp.vec3],
        x: wp.array[wp.vec3] = None,  # Pass `None` if x[:] == 0.0
        additional_Ax: wp.array[wp.vec3] = None,  # Pass `None` if additional_Ax[:] == 0.0
    ):
        """Update residual: r = b - A * x"""
        if x is None:
            self.r.assign(b)
        elif additional_Ax is None:
            wp.launch(
                eval_residual_kernel,
                dim=self.dim,
                inputs=[A_off_diag, A_diag, x, b],
                outputs=[self.r],
                device=self.device,
            )
        else:
            wp.launch(
                eval_residual_kernel_with_additional_Ax,
                dim=self.dim,
                inputs=[A_off_diag, A_diag, x, b, additional_Ax],
                outputs=[self.r],
                device=self.device,
            )

    def step2_update_z(self, inv_M: wp.array[Any]):
        wp.launch(array_mul_kernel, dim=self.dim, inputs=[inv_M, self.r], outputs=[self.z], device=self.device)

    def step3_update_rTz(self, iter: int, dot: Callable = wp.utils.array_inner):
        dot(self.r, self.z, out=self.rTz[iter : iter + 1])

    def step4_update_p(self, iter: int):
        wp.launch(
            update_cg_direction_kernel,
            dim=self.dim,
            inputs=[iter, self.z, self.rTz, self.p],
            outputs=[self.p],
            device=self.device,
        )

    def step5_update_Ap(
        self,
        A_off_diag: SparseMatrixELL,
        A_diag: wp.array[Any],
        additional_Ap: wp.array[wp.vec3] = None,
    ):
        if additional_Ap is None:
            wp.launch(
                ell_mat_vec_mul_kernel,
                dim=self.dim,
                inputs=[A_off_diag, A_diag, self.p],
                outputs=[self.Ap],
                device=self.device,
            )
        else:
            wp.launch(
                ell_mat_vec_mul_add_kernel,
                dim=self.dim,
                inputs=[A_off_diag, A_diag, self.p, additional_Ap],
                outputs=[self.Ap],
                device=self.device,
            )

    def step6_update_pTAp(self, iter: int, dot: Callable = wp.utils.array_inner):
        dot(self.p, self.Ap, out=self.pTAp[iter : iter + 1])

    def step7_update_x_r(self, x: wp.array[wp.vec3], iter: int):
        wp.launch(
            step_cg_kernel,
            dim=self.dim,
            inputs=[iter, self.rTz, self.pTAp, self.p, self.Ap],
            outputs=[x, self.r],
            device=self.device,
        )

    def solve(
        self,
        A_off_diag: SparseMatrixELL,
        A_diag: wp.array[Any],
        x0: wp.array[wp.vec3],  # Pass `None` means x0[:] == 0.0
        b: wp.array[wp.vec3],
        inv_M: wp.array[Any],
        x1: wp.array[wp.vec3],
        iterations: int,
        additional_multiplier: Callable | None = None,
        *,
        dot: Callable = wp.utils.array_inner,
    ):
        """Use the original reduction order unless a capture-safe dot product is supplied."""
        # Prevent out-of-bounds in rTz/pTAp when iterations > maxIter.
        iterations = wp.min(iterations, self.maxIter)

        if x0 is None:
            x1.zero_()
        else:
            x1.assign(x0)

        if additional_multiplier is None:
            self.step1_update_r(A_off_diag, A_diag, b, x0)
        else:
            additional_Ax = additional_multiplier(x0) if x0 is not None else None
            self.step1_update_r(A_off_diag, A_diag, b, x0, additional_Ax)

        # Keep tape recording and externally captured solves on the individual differentiable kernels.
        device = wp.get_device(self.device)
        eager = (
            dot is wp.utils.array_inner
            and iterations > 0
            and self.dim > 0
            and not device.is_capturing
            and device.runtime.tape is None
            and not wp.config.print_launches
            and not wp.config.verify_cuda
            and wp.config.launch_array_access_mode == wp.config.LaunchArrayAccessMode.RELAXED
        )
        if (
            eager
            and device.is_cuda
            and A_diag.dtype in _ell_kernels
            and inv_M.dtype in _array_mul_kernels
            and _cuda_advance_kernels[inv_M.dtype].module.options == step_cg_kernel.module.options
            and all(type(a) is wp.array for a in (inv_M, x1, self.r, self.z, self.p, self.Ap, self.rTz, self.pTAp))
        ):
            self._cuda_solve_iterations(A_off_diag, A_diag, inv_M, x1, iterations, additional_multiplier)
            return
        if eager and device.is_cpu:
            direction = wp.launch(
                _cpu_direction_kernels.get(inv_M.dtype, _cpu_cg_direction),
                dim=1,
                inputs=[0, inv_M, self.r, self.z, self.rTz, self.p],
                device=device,
                record_cmd=True,
            )
            packet_options = _cpu_step_kernels[wp.float32].module.options
            use_packets = (
                not wp.config.verify_fp
                and (packet_options["mode"] or wp.config.mode) == "release"
                and not packet_options["fast_math"]
            )
            advance = wp.launch(
                _cpu_step_kernels.get(A_diag.dtype, _cpu_cg_step),
                dim=1,
                inputs=[0, A_off_diag, A_diag, None, self.p, self.Ap, self.rTz, self.pTAp, x1, self.r, use_packets],
                device=device,
                record_cmd=True,
            )
            for iteration in range(iterations):
                direction.set_param_by_name("iteration", iteration)
                direction.launch()
                if additional_multiplier is not None:
                    # The callback may return new storage or replace the sparse matrix backing arrays.
                    advance.set_param_by_name("additional_Ap", additional_multiplier(self.p))
                    advance.set_param_by_name("matrix", A_off_diag)
                advance.set_param_by_name("iteration", iteration)
                advance.launch()
            return

        for iter in range(iterations):
            self.step2_update_z(inv_M)
            self.step3_update_rTz(iter, dot)
            self.step4_update_p(iter)

            if additional_multiplier is None:
                self.step5_update_Ap(A_off_diag, A_diag)
            else:
                additional_Ap = additional_multiplier(self.p)
                self.step5_update_Ap(A_off_diag, A_diag, additional_Ap)

            self.step6_update_pTAp(iter, dot)
            self.step7_update_x_r(x1, iter)


if __name__ == "__main__":
    wp.init()
    dim = 100000
    diag_term = 5.0

    A_off_diag = SparseMatrixELL()
    A_diag = wp.zeros(dim, dtype=wp.float32)
    A_off_diag.num_nz = wp.zeros(dim, dtype=wp.int32)
    A_off_diag.nz_ell = wp.zeros(shape=(2, dim), dtype=NonZeroEntry)
    b = wp.zeros(dim, dtype=wp.vec3)
    x0 = wp.zeros(dim, dtype=wp.vec3)
    x1 = wp.zeros(dim, dtype=wp.vec3)
    wp.launch(generate_test_data_kernel, dim=dim, inputs=[dim, diag_term], outputs=[A_off_diag, A_diag, b, x0])

    inv_M = wp.array([1.0 / diag_term] * dim, dtype=float)

    solver = PcgSolver(dim, device="cuda:0")
    solver.solve(A_off_diag, A_diag, x0, b, inv_M, x1, iterations=30)

    rTr = wp.zeros(1, dtype=float)
    wp.utils.array_inner(solver.r, solver.r, out=rTr)
    print(rTr.numpy()[0])  # noqa: T201
