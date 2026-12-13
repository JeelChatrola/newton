# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.featherstone import kernels
from newton.tests.unittest_utils import add_function_test, get_test_devices


def _build_model(device):
    """Interleave 2-DOF and 10-DOF articulations so each size group is non-contiguous in the model."""
    builder = newton.ModelBuilder()
    for i in range(4):
        joint_types = ("revolute", "revolute") if i % 2 == 0 else ("free", "ball", "revolute")
        parent = -1
        joints = []
        for j, joint_type in enumerate(joint_types):
            child = builder.add_link()
            builder.add_shape_box(child, hx=0.1, hy=0.05, hz=0.05)
            xform = wp.transform((2.0 * i, 0.0, 1.0) if parent == -1 else (0.2, 0.0, 0.0), wp.quat_identity())
            if joint_type == "free":
                joints.append(builder.add_joint_free(child, parent=parent, parent_xform=xform))
            elif joint_type == "ball":
                joints.append(builder.add_joint_ball(parent, child, parent_xform=xform))
            else:
                axis = newton.Axis.Y if j % 2 else newton.Axis.Z
                joints.append(builder.add_joint_revolute(parent, child, parent_xform=xform, axis=axis))
            parent = child
        builder.add_articulation(joints)
    builder.joint_armature = [0.01] * builder.joint_dof_count
    model = builder.finalize(device=device, requires_grad=True)
    model.joint_qd.assign(np.random.default_rng(42).uniform(-1.0, 1.0, model.joint_dof_count).astype(np.float32))
    return model


@wp.kernel
def _joint_qd_loss(joint_qd: wp.array[float], loss: wp.array[float]):
    tid = wp.tid()
    wp.atomic_add(loss, 0, joint_qd[tid] * joint_qd[tid])


def _simulate(model, **solver_kwargs):
    """Return the final joint velocities and the loss gradients with respect to the initial
    joint velocities and the joint armature."""
    solver = newton.solvers.SolverFeatherstone(model, **solver_kwargs)
    # the armature array is shared with the model, so clear what an earlier run deposited
    solver.joint_armature_effective.grad.zero_()
    states = [model.state() for _ in range(3)]
    control = model.control()
    loss = wp.zeros(1, dtype=float, device=model.device, requires_grad=True)
    tape = wp.Tape()
    with tape:
        for i in range(2):
            solver.step(states[i], states[i + 1], control, None, 1.0e-3)
        wp.launch(
            _joint_qd_loss, model.joint_dof_count, inputs=[states[-1].joint_qd], outputs=[loss], device=model.device
        )
    tape.backward(loss)
    return (
        states[-1].joint_qd.numpy(),
        states[0].joint_qd.grad.numpy(),
        solver.joint_armature_effective.grad.numpy().copy(),
    )


def test_tile_gemm_mixed_articulation_sizes(test, device):
    """Match the non-tile path in forward and backward when articulations differ in size.

    The armature gradient is compared too: the fused tile kernel factors
    H + diag(armature) without an adj_dense_cholesky behind it, so its only
    armature route is the solve adjoint's direct deposit (previously the
    tile path's armature gradient was exactly zero)."""
    model = _build_model(device)
    expected_qd, expected_grad, expected_arm_grad = _simulate(model)
    test.assertGreater(np.abs(expected_grad).max(), 0.0)
    test.assertGreater(np.abs(expected_arm_grad).max(), 0.0)
    qd, grad, arm_grad = _simulate(model, use_tile_gemm=True)
    np.testing.assert_allclose(qd, expected_qd, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(grad, expected_grad, rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(arm_grad, expected_arm_grad, rtol=1e-3, atol=1e-4)


class TestFeatherstoneTileGemm(unittest.TestCase):
    def test_cpu_inertia_products(self):
        """Keep per-articulation offsets, partial packets and strided workspaces intact."""
        rng = np.random.default_rng(316)
        widths = [3, 8, 11]
        heights = [2, 4, 5]
        inner = [7, 2, 6]

        def storage(sizes, strided):
            offsets = np.cumsum([3, *(size + 2 for size in sizes[:-1])], dtype=np.int32)
            size = int(offsets[-1] + sizes[-1] + 2)
            data = wp.array(rng.normal(size=size * (2 if strided else 1)), dtype=float)
            return data, data[::2] if strided else data, wp.array(offsets, dtype=int)

        with wp.ScopedDevice("cpu"):
            dims = [wp.array(x, dtype=int) for x in (heights, widths, inner)]
            for strided in (False, True):
                _, a, offsets_a = storage([m * k for m, k in zip(heights, inner, strict=True)], strided)
                _, b, offsets_b = storage([n * k for n, k in zip(widths, inner, strict=True)], strided)
                for transpose_a in (False, True):
                    base, reference, offsets_c = storage([m * n for m, n in zip(heights, widths, strict=True)], strided)
                    candidate = wp.clone(base)
                    actual = candidate[::2] if strided else candidate
                    inputs = [*dims, transpose_a, False, offsets_a, offsets_b, offsets_c, a, b]
                    wp.launch(kernels.eval_dense_gemm_batched, len(widths), inputs=inputs, outputs=[reference])
                    wp.launch(kernels.eval_dense_gemm_cpu, len(widths), inputs=inputs, outputs=[actual])
                    np.testing.assert_array_equal(base.numpy().view(np.uint32), candidate.numpy().view(np.uint32))


def test_parallel_inertia_products(test, device):
    """Each articulation must keep its own packed matrix offsets and dot-product order."""
    model = _build_model(device)
    control = model.control()

    def advance(parallel):
        solver = newton.solvers.SolverFeatherstone(model)
        test.assertTrue(solver._parallel_gemm)
        solver._parallel_gemm = parallel
        a, b = model.state(requires_grad=False), model.state(requires_grad=False)
        for _ in range(4):
            solver.step(a, b, control, None, 1.0e-3)
            a, b = b, a
        return [matrix.numpy() for matrix in (solver.P, solver.H, a.body_q, a.body_qd)]

    for actual, expected in zip(advance(True), advance(False), strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_tiled_inertia_assembly(test, device):
    """Preserve packed matrix bits and live dynamics with parallel tiled assembly."""
    model = _build_model(device)
    reference = newton.solvers.SolverFeatherstone(model, use_tile_gemm=True)
    reference._parallel_gemm = False  # Keep the same tiled product and solve after the legacy assembly.
    solver = newton.solvers.SolverFeatherstone(model, use_tile_gemm=True)
    control = model.control()
    runs = [(s, model.state(requires_grad=False), model.state(requires_grad=False)) for s in (reference, solver)]
    for step, force in enumerate((0.25, -0.5, 0.75)):
        control.joint_f.fill_(force)
        for current, a, b in runs:
            if step == 1:
                # Both assemblers leave structurally empty entries alone. Signed zero makes this observable.
                current.J.fill_(-0.0)
                current.M.fill_(-0.0)
            current.step(a, b, control, None, 1.0e-3)
        for name in ("J", "M"):
            actual, expected = (getattr(s, name).numpy().view(np.uint32) for s in (solver, reference))
            np.testing.assert_array_equal(actual, expected, err_msg=name)
        for name in ("joint_q", "joint_qd", "body_q", "body_qd"):
            expected, actual = (getattr(b, name).numpy() for _, _, b in runs)
            np.testing.assert_array_equal(actual, expected, err_msg=name)
        runs = [(s, b, a) for s, a, b in runs]
    # Parity alone also passes if the tiled forward path silently falls back to legacy assembly.
    test.assertIn("assemble_inertia_rows", {kernel.key for kernel in solver._step_commands[0]._commands})


add_function_test(
    TestFeatherstoneTileGemm,
    "test_tiled_inertia_assembly",
    test_tiled_inertia_assembly,
    devices=[device for device in get_test_devices() if device.is_cuda],
)


add_function_test(
    TestFeatherstoneTileGemm,
    "test_parallel_inertia_products",
    test_parallel_inertia_products,
    devices=[device for device in get_test_devices() if device.is_cuda],
)


add_function_test(
    TestFeatherstoneTileGemm,
    "test_tile_gemm_mixed_articulation_sizes",
    test_tile_gemm_mixed_articulation_sizes,
    devices=get_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
