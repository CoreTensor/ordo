# SPDX-FileCopyrightText: 2026 CoreTensor Inc.
# SPDX-License-Identifier: Apache-2.0
#
# predicated.s — Demonstrates PBRA divergence
#
# If LANE_ID < 8: r1 = 100
# Else:            r1 = 200

    SREG r2, LANE_ID          # r2 = lane_id
    ADDI r3, r0, 8            # r3 = 8
    CMP.LT p0, r2, r3        # p0 = (lane_id < 8)

    PBRA p0, is_low
    # Not taken path: lane_id >= 8
    ADDI r1, r0, 200
    RET                       # reconverge after PBRA

is_low:
    # Taken path: lane_id < 8
    ADDI r1, r0, 100
    RET
