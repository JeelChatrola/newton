# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Reuse argument packing for repeated Warp kernel launches."""

from struct import pack

import numpy as np
import warp as wp
from warp._src.codegen import StructInstance


def _argument_key(arg):
    if type(arg) is wp.array or arg is None or type(arg) is int:
        return arg
    if isinstance(arg, int):
        return type(arg), int(arg)
    if type(arg) is float:
        return float, pack("d", arg)
    if type(arg) in (wp.vec3, wp.quat):
        return type(arg), bytes(arg)
    if isinstance(arg, StructInstance):
        # Keep the struct alive with the command and repack after a field changes.
        return type(arg), id(arg), arg, bytes(arg.__ctype__())
    if type(arg) in (np.float32, np.float64):
        return type(arg), arg.tobytes()
    # Interop objects and array subclasses can change their storage or layout.
    return NotImplemented


def launch_cached(previous, kernel, *, dim, inputs, outputs=(), device, block_dim=256, record_tape=True, tiled=False):
    """Return the last packed command. On CUDA, submit to the current stream."""
    device = wp.get_device(device)
    if device.is_cpu and not wp.config.enable_cpu_blocks and 0 < block_dim <= 1024:
        block_dim = 1
    bounds = tuple(dim) if isinstance(dim, (list, tuple)) else dim
    positive_dim = (
        all(type(size) is int and size > 0 for size in bounds)
        if isinstance(bounds, tuple)
        else type(bounds) is int and bounds > 0
    )
    key = None
    if (
        positive_dim
        and device.runtime.tape is None
        and not wp.config.print_launches
        and not wp.config.verify_cuda
        and wp.config.launch_array_access_mode == wp.config.LaunchArrayAccessMode.RELAXED
    ):
        args = tuple(map(_argument_key, (*inputs, *outputs)))
        if NotImplemented not in args:
            executable = kernel.module.load(device, block_dim)
            key = (kernel, executable, bounds, block_dim, tiled, args)
            if previous is not None and previous[0] == key:
                previous[1].launch()
                return previous

    launch = wp.launch_tiled if tiled else wp.launch
    command = launch(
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


class LaunchCache:
    """Keep one packed command per kernel used by a solver or objective."""

    def __init__(self):
        self._commands = {}

    def __call__(self, kernel, *, dim, inputs, outputs=(), device, block_dim=256, tiled=False):
        self._commands[kernel] = launch_cached(
            self._commands.get(kernel),
            kernel,
            dim=dim,
            inputs=inputs,
            outputs=outputs,
            device=device,
            block_dim=block_dim,
            tiled=tiled,
        )
