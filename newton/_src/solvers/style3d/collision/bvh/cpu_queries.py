# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Reuse buffered BVH neighbor lists between eager CPU cloth steps."""

import numpy as np
import warp as wp

from newton._src.geometry.kernels import vertex_adjacent_to_triangle

from .kernels import _edges_near, _vertex_near_triangle


@wp.kernel(enable_backward=False)
def _buffer_candidates(
    tree: wp.uint64,
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    query_radius: float,
    padding: float,
    candidates: wp.array2d[int],
    overflow: wp.array[int],
):
    i = wp.tid()
    query = wp.bvh_query_aabb(
        tree, lower[i] - wp.vec3(query_radius) - wp.vec3(padding), upper[i] + wp.vec3(query_radius) + wp.vec3(padding)
    )
    count = int(0)
    other = int(-1)
    while wp.bvh_query_next(query, other):
        if count == candidates.shape[1] - 1:
            wp.atomic_max(overflow, 0, 1)
            break
        count += 1
        candidates[i, count] = other
    candidates[i, 0] = count


@wp.func
def _visit_order(tree: wp.uint64, order: wp.array[int]):
    query = wp.bvh_query_aabb(tree, wp.vec3(-wp.inf), wp.vec3(wp.inf))
    index = int(-1)
    slot = int(0)
    while wp.bvh_query_next(query, index):
        order[slot] = index
        slot += 1


@wp.kernel(enable_backward=False)
def _read_orders(tri_tree: wp.uint64, edge_tree: wp.uint64, triangles: wp.array[int], edges: wp.array[int]):
    if wp.tid() == 0:
        _visit_order(tri_tree, triangles)
    else:
        _visit_order(edge_tree, edges)


def _make_query(kind):
    @wp.kernel(enable_backward=False, module="unique")
    def query(
        target_lower: wp.array[wp.vec3],
        target_upper: wp.array[wp.vec3],
        edge_lower: wp.array[wp.vec3],
        edge_upper: wp.array[wp.vec3],
        x: wp.array[wp.vec3],
        edges: wp.array2d[int],
        triangles: wp.array2d[int],
        radius: float,
        max_dist: float,
        candidates: wp.array2d[int],
        results: wp.array2d[int],
        disjoint: wp.array2d[int],
    ):
        i = wp.tid()
        v0, v1 = int(0), int(0)
        x0, x1 = wp.vec3(), wp.vec3()
        lower, upper = wp.vec3(), wp.vec3()
        if wp.static(kind == "vf"):
            x0 = wp.vec3(x[i])
            lower, upper = x0 - wp.vec3(radius), x0 + wp.vec3(radius)
        elif wp.static(kind == "ee"):
            v0, v1 = int(edges[i, 2]), int(edges[i, 3])
            x0, x1 = wp.vec3(x[v0]), wp.vec3(x[v1])
            lower, upper = wp.min(x0, x1) - wp.vec3(radius), wp.max(x0, x1) + wp.vec3(radius)
        else:
            lower, upper = edge_lower[i] - wp.vec3(radius), edge_upper[i] + wp.vec3(radius)

        count = int(0)
        disjoint_count = int(0)
        for j in range(1, candidates[i, 0] + 1):
            if count >= results.shape[0] - 1:
                break
            other = candidates[i, j]
            if wp.static(kind == "ee"):
                if other <= i:
                    continue
            a, b = target_lower[other], target_upper[other]
            if (
                lower[0] > b[0]
                or upper[0] < a[0]
                or lower[1] > b[1]
                or upper[1] < a[1]
                or lower[2] > b[2]
                or upper[2] < a[2]
            ):
                continue
            if wp.static(kind == "vf"):
                t0, t1, t2 = triangles[other, 0], triangles[other, 1], triangles[other, 2]
                if vertex_adjacent_to_triangle(i, t0, t1, t2) or not _vertex_near_triangle(
                    x0, x[t0], x[t1], x[t2], max_dist
                ):
                    continue
            elif wp.static(kind == "ee"):
                v2, v3 = edges[other, 2], edges[other, 3]
                if v0 == v2 or v0 == v3 or v1 == v2 or v1 == v3 or not _edges_near(x0, x1, x[v2], x[v3], max_dist):
                    continue
            count += 1
            results[count, i] = other
            if wp.static(kind == "ef"):
                v0, v1 = int(edges[i, 2]), int(edges[i, 3])
                t0, t1, t2 = triangles[other, 0], triangles[other, 1], triangles[other, 2]
                if not vertex_adjacent_to_triangle(v0, t0, t1, t2) and not vertex_adjacent_to_triangle(v1, t0, t1, t2):
                    disjoint_count += 1
                    disjoint[disjoint_count, i] = other
        results[0, i] = count
        if wp.static(kind == "ef"):
            disjoint[0, i] = disjoint_count

    return query


_queries = tuple(_make_query(kind) for kind in ("vf", "ee", "ef"))


class BufferedQueries:
    """Keep a bounded, traversal-ordered candidate superset for each query."""

    def __init__(self, collision):
        model = collision.model
        self.counts = (model.particle_count, model.edge_count, model.edge_count)
        self.tables = [wp.empty((n, 65), dtype=int, device=model.device) for n in self.counts]
        self.orders = [wp.empty(n, dtype=int, device=model.device) for n in (model.tri_count, model.edge_count)]
        self.overflow = wp.empty(1, dtype=int, device=model.device)
        self.reference = None
        self.ef_snapshot = None
        self.disjoint = None
        self.reused = False
        self.retry_after = 0

    def untangling_candidates(self, collision):
        """Use the filtered table while the input and both connectivity arrays still match."""
        if self.ef_snapshot is None:
            return collision.broad_phase_ef
        rows, cols = self.ef_snapshot.shape
        current = collision.broad_phase_ef.numpy()[:rows, :cols]
        if (
            np.array_equal(current, self.ef_snapshot)
            and np.array_equal(collision.model.edge_indices.numpy(), self.topology[1])
            and np.array_equal(collision.model.tri_indices.numpy(), self.topology[0])
        ):
            return self.disjoint
        return collision.broad_phase_ef

    def apply(self, collision, x):
        self.ef_snapshot = None
        if self.retry_after:
            self.retry_after -= 1
            return False
        model = collision.model
        r = collision.radius
        tri, edge = collision.tri_bvh, collision.edge_bvh
        if (
            self.counts != (len(x), len(edge.lower_bounds), len(edge.lower_bounds))
            or len(tri.lower_bounds) != self.orders[0].size
        ):
            return False
        outputs = (collision.broad_phase_vf, collision.broad_phase_ee, collision.broad_phase_ef)
        if any(
            out.ndim != 2 or out.shape[0] < 1 or out.shape[1] < count
            for count, out in zip(self.counts, outputs, strict=True)
        ):
            return False
        if not (np.isfinite(r) and r > 0) or any(
            tree.bvh.lowers is not tree.lower_bounds or tree.bvh.uppers is not tree.upper_bounds for tree in (tri, edge)
        ):
            return False

        # A rebuild of the underlying Warp BVH can change candidate order even with identical coordinates.
        wp.launch(_read_orders, 2, inputs=[tri.bvh.id, edge.bvh.id, *self.orders], device=model.device)
        pos = x.numpy()
        topology = (model.tri_indices.numpy(), model.edge_indices.numpy(), *(a.numpy() for a in self.orders))
        skin = 2.0 * r
        if (
            self.reference is None
            or self.radius != r
            or not all(np.array_equal(a, b) for a, b in zip(self.topology, topology, strict=True))
            or not np.all(np.abs(np.subtract(pos, self.reference, dtype=np.float64)) <= skin)
        ):
            if self.reference is not None and not self.reused:
                # Fast motion invalidated the buffer immediately; let direct traversal handle the next frames.
                self.retry_after = 7
                self.reference = None
                return False
            self.reused = False
            if not np.isfinite(pos).all():
                self.reference = None
                return False
            # Both query and target vertices can move by skin. Allow extra slack for float32 AABB rounding.
            padding = 4.0 * skin + 32.0 * np.finfo(np.float32).eps * (1.0 + float(np.abs(pos).max()) + r)
            if padding > np.finfo(np.float32).max:
                self.reference = None
                return False
            self.overflow.zero_()
            for (tree, lower, upper, offset), table in zip(
                (
                    (tri, x, x, r),
                    (edge, edge.lower_bounds, edge.upper_bounds, 0.0),
                    (tri, edge.lower_bounds, edge.upper_bounds, r),
                ),
                self.tables,
                strict=True,
            ):
                wp.launch(
                    _buffer_candidates,
                    table.shape[0],
                    inputs=[tree.bvh.id, lower, upper, offset, padding, table, self.overflow],
                    device=model.device,
                )
            self.reference = pos.copy()
            self.radius = r
            self.topology = tuple(a.copy() for a in topology)
            if self.overflow.numpy()[0]:
                self.reference = None
                self.retry_after = 7
                return False
        else:
            self.reused = True
        disjoint_shape = (min(collision.broad_phase_ef.shape[0], self.tables[-1].shape[1]), self.counts[-1])
        if self.disjoint is None or self.disjoint.shape != disjoint_shape:
            self.disjoint = wp.empty(disjoint_shape, dtype=int, device=model.device)
        for kernel, tree, table, result in zip(
            _queries,
            (tri, edge, tri),
            self.tables,
            (collision.broad_phase_vf, collision.broad_phase_ee, collision.broad_phase_ef),
            strict=True,
        ):
            wp.launch(
                kernel,
                table.shape[0],
                inputs=[
                    tree.lower_bounds,
                    tree.upper_bounds,
                    edge.lower_bounds,
                    edge.upper_bounds,
                    x,
                    model.edge_indices,
                    model.tri_indices,
                    r,
                    r * 3.0,
                    table,
                    result,
                    self.disjoint,
                ],
                device=model.device,
            )
        self.ef_snapshot = collision.broad_phase_ef.numpy()[: disjoint_shape[0], : disjoint_shape[1]].copy()
        return True
