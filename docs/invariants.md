# Verified Invariants

Machine-checked invariants in `tests/proofs/` (run with `z3` via `tests/proofs/test_proofs.py`) and property tests in `tests/test_properties.py` guard the indexing, streaming, memory-limit, and boundary contracts of `mlx-segment-ct`.

## Upsampling and Score Restoration (`upsample_restoration.smt2`)

1. **64-bit paired-channel indexing (`AutomaticUpsample`)**: When `LARGE_INDEX` is enabled, both `index` and `next = index + OUTPUT_SPATIAL` use `ulong` (`uint64`) arithmetic, ensuring `index < next < B * OC * OUTPUT_SPATIAL` without 32-bit wraparound past $2^{32}$ elements.
2. **Parity tap bounds (`AutomaticUpsample`)**: For every output parity `phase` in `[0, 7]` and active `tap_mask` (`(tap_mask & ~phase) == 0`), each kernel tap coordinate `tap = 1 - odd + 2 * second` stays inside `{0, 1, 2}`.
3. **Strip halo bounds (`ScoreRestorer.row_strips`)**: Snapping strip boundaries to `boundary - (boundary % 2)` keeps offsets even (preserving round-to-even ties) and guarantees every floor cell `[start, stop)` has both interpolation corners inside the `[start, min(stop + 1, rows))` strip slice.

## Streaming Ring and Sliding-Window Coverage (`streaming_ring.smt2`)

1. **Ring slice partitioning (`ring_slices`)**: For `1 <= length <= depth`, `ring_slices(origin, length, depth)` partitions `[0, length)` into 1 or 2 contiguous slices targeting disjoint ring slots inside `[0, depth)`.
2. **Window placement coverage (`window_starts`)**: For `size >= patch >= 1` and `1 <= step <= patch`, windows start at `0`, end at `size`, stay within `[0, size]`, and cover every voxel `v` in `[0, size)`.
3. **Ring slot clearance (`_stream_scores_metal`)**: Clearing `clear_len = min(hi - lo, padded_0 - depth - lo)` zeroes each slot if and only if that slot will be reused at `plane + depth < padded_0`.

## Point Windows, Click Clamping, and Projections (`point_window.smt2`)

1. **Correction window bounds (`_get_window_idx`)**: For `size >= roi >= 1`, both centered and margin-offset (`center_only=False`) windows are clamped to `[0, size]` with positive width (`roi` for offset windows and even `roi`).
2. **Click coordinate clamping (`connected_components_combine`)**: Clamping rounded coordinates to `[0, dim - 1]` guarantees valid spatial indexing even when floating-point coordinates near the edge (such as `127.6`) round to `dim`.
3. **32-bit unsigned projection guard (`vista_arm_projection`)**: Guarding `tail = ROWS > 16 ? ROWS - 16 : 0` prevents `uint32` underflow when `ROWS < 16` and keeps `interior_end = 16 + (tail / 64) * 64` aligned and bounded.
