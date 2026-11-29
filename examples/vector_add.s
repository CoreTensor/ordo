# SPDX-FileCopyrightText: 2026 CoreTensor Inc.
# SPDX-License-Identifier: Apache-2.0
#
# vector_add.s — C[i] = A[i] + B[i]
#
# Memory layout (set up by command buffer or test harness):
#   PARAM_LO/PARAM_HI = address of parameter block
#   param[0..3] = addr_A (u32)
#   param[4..7] = addr_B (u32)
#   param[8..11] = addr_C (u32)
#
# Each thread processes one element.

    # Get global thread index
    SREG r1, GLOBAL_X         # r1 = global thread id

    # Load parameter base address
    SREG r10, PARAM_LO        # r10 = param_addr low 32 bits

    # Load A, B, C base addresses from parameter block
    LDW r2, r10, 0            # r2 = addr_A
    LDW r3, r10, 4            # r3 = addr_B
    LDW r4, r10, 8            # r4 = addr_C

    # Compute byte offset: thread_id * 4
    SHLI r5, r1, 2            # r5 = thread_id * 4

    # Compute element addresses
    ADD r6, r2, r5            # r6 = &A[i]
    ADD r7, r3, r5            # r7 = &B[i]
    ADD r8, r4, r5            # r8 = &C[i]

    # Load A[i] and B[i]
    LDW r20, r6, 0            # r20 = A[i]
    LDW r21, r7, 0            # r21 = B[i]

    # Compute C[i] = A[i] + B[i]
    ADD r22, r20, r21         # r22 = A[i] + B[i]

    # Store result
    STW r22, r8, 0            # C[i] = result

    RET
