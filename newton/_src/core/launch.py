# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Reuse argument packing for repeated CUDA kernel launches."""

import warp as wp


def launch_cached(previous, kernel, *, dim, inputs, outputs=(), device, block_dim=256, record_tape=True):
    """Return the last packed CUDA command. Always submit to the current stream."""
    device = wp.get_device(device)
    key = None
    if (
        device.is_cuda
        and dim > 0
        and device.runtime.tape is None
        and not wp.config.print_launches
        and not wp.config.verify_cuda
        and wp.config.launch_array_access_mode == wp.config.LaunchArrayAccessMode.RELAXED
        # Interop objects and array subclasses can expose a new pointer or layout on each call.
        and all(arg is None or type(arg) is wp.array or isinstance(arg, int) for arg in (*inputs, *outputs))
    ):
        executable = kernel.module.load(device, block_dim)
        key = (kernel, executable, dim, block_dim, inputs, outputs)
        if previous is not None and previous[0] == key:
            previous[1].launch()
            return previous

    command = wp.launch(
        kernel,
        dim=dim,
        inputs=inputs,
        outputs=outputs,
        device=device,
        block_dim=block_dim,
        record_tape=record_tape,
        record_cmd=key is not None,
    )
    if key is not None and command is not None:
        command.launch()
        return key, command
    return None
