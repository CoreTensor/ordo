# SPDX-FileCopyrightText: 2026 CoreTensor Inc.
# SPDX-License-Identifier: Apache-2.0
#
# reduction.s — Sum reduction using shared memory + barrier
#
# Each thread loads one value from global memory, stores to shared mem,
# then performs tree reduction within the workgroup.
#
# Assumes: 16 threads in workgroup, input address in PARAM_LO

    # Get lane id and input address
    SREG r1, LOCAL_X          # r1 = local thread index
    SREG r10, PARAM_LO        # r10 = input base address

    # Load input[local_x]
    SHLI r2, r1, 2            # r2 = local_x * 4
    ADD r3, r10, r2           # r3 = &input[local_x]
    LDW r4, r3, 0             # r4 = input[local_x]

    # Store to shared memory: shared[local_x] = input[local_x]
    # Use offset 64 to avoid SREG metadata region (0..36)
    ADDI r5, r0, 64           # r5 = base shared offset
    ADD r6, r5, r2            # r6 = shared offset for this thread
    STSW r4, r6, 0            # shared[64 + local_x*4] = input[local_x]

    # Synchronize all threads
    BAR_WG

    # Tree reduction: stride = 8, 4, 2, 1
    # stride = 8
    ADDI r7, r0, 8
    CMP.LT p0, r1, r7        # only threads 0..7
    PBRA p0, reduce8
    BRA done8
reduce8:
    SHLI r8, r7, 2            # stride_bytes = 8 * 4 = 32
    ADD r9, r6, r8            # partner offset
    LDSW r11, r9, 0           # load partner value
    LDSW r12, r6, 0           # load own value
    ADD r12, r12, r11         # sum
    STSW r12, r6, 0           # store back
    RET                       # reconverge
done8:
    RET                       # reconverge
