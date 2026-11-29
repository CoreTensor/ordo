# SPDX-FileCopyrightText: 2026 CoreTensor Inc.
# SPDX-License-Identifier: Apache-2.0
#
# dispatch_add.cmd — Dispatch vector_add kernel + signal fence
#
# This command buffer dispatches a 1x1x1 grid of 16x1x1 workgroups
# to run the vector_add kernel.
#
# Kernel binary must be loaded at kernel_addr=0x10000
# Parameters at param_addr=0x20000

DISPATCH kernel_addr=0x10000 param_addr=0x20000 desc_root=0 grid_x=1 grid_y=1 grid_z=1 group_x=16 group_y=1 group_z=1
SIGNAL_FENCE fence_addr=0x100 fence_value=1
