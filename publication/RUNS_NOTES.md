# Run notes

## Two-stream (TSI), 2026-12-01

Binary: `/home/ivanzait/proj/Vlasiator/vlasiator_hermite/vlasiator`, commit a440b62f + uncommitted
roundtrip-before-bulk-write patch (vlasiator.cpp, parameters.cpp), built 2026-11-30 16:39; the patch is now commit
6bd38497 on hermite_cesaro. The rescale run uses hermite_cesaro f02fbd7d (hybrid reconstruction rescaled to the stored
density sum(c^2)/(1 - delta^2)), built 2026-12-07 16:52.
Setup: `two_stream_original.cfg` (MultiPeak, 256 x 1 x 1 cells, t_max = 60, 61 bulk files, v-mesh +-1200 km/s,
VDF in every cell). Same cfg in all runs except `[io] system_write_distribution_compressed` and `[Asterix]`.
Slurm: 2 nodes, 32 MPI tasks x 2 threads (64 cores), 64 GB, all on carrington nodes
(AMD zen2, 64 cores, 514 GB, features c,amd,zen2,c8) via the Vlasiator-CI reservation; the rescale run on ukko3
nodes (same job layout, no reservation).

| run (RUNS/TSI/...) | job | nodes | Asterix | walltime |
|---|---|---|---|---|
| two_stream_original          | 3260595 | carrington-[804-805] | off | 3:55 |
| two_stream_hermite_roundtrip | 3261184 | carrington-[801-802] | hermite_roundtrip, max_order 80, tol 0.003 | 42:50 |
| two_stream_hermite_spectra   | 3261793 | carrington-[801-802] | state, method HERMITE, compressed bulk output, max_order 80, tol 0.003 | 4:52 |
| two_stream_hermite_rescale   | 3353258 | ukko3-[801,803]      | hermite_roundtrip + density rescale, max_order 80, tol 0.003 | 1:20:24 |

### Round-trip accuracy (difference from the original run)

Bulk file i of each run against file i of the original (`publication/tsi_comparison.py`, `tsi_error_growth.png`).
Mass: total mass / initial - 1. rho, T_par, T_perp: relative L2 norm over x. Vx, By: L2 norm over x divided by the
largest norm of the original over the run.

| t | run | mass | blocks / original | rho | T_par | T_perp | Vx | By |
|---|---|---|---|---|---|---|---|---|
| 5  | hybrid         | -5.2e-3 | 1.84 | 5.2e-3 | 3.6e-4 | 5.4e-2 | 1.4e-5 | 2.7e-5 |
| 5  | Cesaro+rescale | -1.1e-6 | 1.85 | 2.3e-6 | 6.4e-4 | 5.4e-2 | 1.5e-5 | 2.7e-5 |
| 30 | hybrid         | -3.2e-2 | 2.93 | 3.3e-2 | 2.2e-2 | 2.5e-2 | 4.5e-2 | 3.7e-2 |
| 30 | Cesaro+rescale | -8.4e-6 | 2.97 | 7.4e-3 | 1.4e-2 | 2.9e-2 | 3.8e-2 | 2.2e-2 |
| 60 | hybrid         | -1.1e-1 | 1.07 | 1.1e-1 | 9.7e-2 | 7.3e-2 | 1.4e-1 | 1.3e-1 |
| 60 | Cesaro+rescale | -5.3e-5 | 1.11 | 2.0e-2 | 8.6e-2 | 7.7e-2 | 6.8e-2 | 3.3e-2 |

- No run blows up. Without the rescale the hybrid round trip loses mass at every call (0.5 % by t = 5, 11 % by t = 60);
  the rescale keeps it to 5e-5 and cuts the rho, Vx and By errors at t = 60 by 5x, 2x and 4x. The block count and
  the time step stay those of the hybrid run (469 steps both).
- Growth rate (`publication/tsi_comparison.py`, half the slope of ln<By^2 + Bz^2> from its minimum to 1 % of its
  peak, t = 1.0-23.0 s): original 0.2368 1/s, Cesaro+rescale 0.2361 1/s (-0.28 %); from <|E|^2> 0.2444 vs
  0.2442 1/s (-0.10 %).
- File i of the two runs is up to 0.16 s apart (dynamic dt). In the linear phase the profile errors of B, E and V
  follow this offset (correlation 0.99 with |dt| over t = 2-23 s): ~11 % at dt = 0.16 s, 0.1-2 % where dt < 0.02 s.
- T_perp (~5-8 %) is the largest error of both and is not changed by the rescale: the cold beams (0.1 MK across B
  against 6.5 MK along) are broadened by the reconstruction, a shape error.
- A Riesz round trip (vlasiator_hermite hermite_riesz 133c59d5, RUNS/TSI/two_stream_hermite_riesz, also rescaled) gives the
  same moments as Cesaro+rescale but 1.5-7x the original's blocks (1.8x those of Cesaro+rescale at t = 5) and 60x more
  mass outside the original's velocity cells; it timed out at t = 56 on ukko3.

### Compression (spectra run vs original)

- du of the 61 bulk files: original 35.89 GB, spectra (`bulk_compressed.*`) 5.54 GB -> **6.5x**.
- VDF part only, summed over the `(IO) INFO: Hermite VDF output` log lines (62 writes incl. initial-grid):
  coefficients 5.62 GB vs dense block bytes 35.44 GB -> **6.3x** (block ids not counted in the dense bytes).
- Every cell hits the order cap (80, 88,560 float32 coefficients per cell, 354 KB) at every write; mean delta 0.076
  (0.05 at t = 0, ~0.11-0.12 later) never reaches tol 0.003. The coefficient size is constant, the dense VDF grows
  with the beams (109 MB at t = 0 -> 1.56 GB at t = 60), so the ratio goes from 1.2x to 17x over the run.
- The roundtrip run's own bulk files are 46.6 GB, 30 % more than the original (extra blocks from the reconstruction).

### Performance (phiprof_0.txt, average over processes)

| timer [s] | original | roundtrip | spectra |
|---|---|---|---|
| main (total)        | 232   | 2566  | 288.5 |
| Propagate           | 178.7 | 2506  | 179.0 |
| Velocity-space      | 123.8 | 160.4 | 123.9 |
| Spatial-space       | 52.7  | 66.7  | 53.0  |
| Hermite round trip  | -     | 2277 (60 calls, 38 s each) | - |
| write-system        | 43.0  | 46.5  | 98.9  |
| velocityspaceIO     | 25.2  | 29.4  | 77.7  |
| hermite-transform   | -     | -     | 62.0 (61 calls, 1.0 s each) |
| hermite-write       | -     | -     | 15.6  |
| timesteps           | 423   | 469   | 423   |
| s per timestep (log)| 0.547 | 5.47  | 0.681 |

- Spectra output costs +56 s (+24 %) over the run: the forward transform (1.0 s per write for 256 cells at order 80)
  plus writing; the coefficient write (15.6 s) is faster than the original VDF write (25.2 s).
- The roundtrip is 38 s per call against ~1 s for the forward transform alone, so the reconstruction (and block
  mask / Cesaro evaluation) dominates; it takes 89 % of the roundtrip run's walltime.
- The roundtrip run took 469 steps against 423 (smaller dt from the changed VDFs), so per-step numbers are not
  one to one.
- Rescale run (ukko3, not comparable with the carrington numbers above): main 4819 s, Hermite round trip 4515 s
  (60 calls, 75 s each), 469 timesteps.

## Reconnection, 2026-12-01 and 2026-12-08

Binaries: original and hybrid roundtrip use the TSI binary of 2026-11-30 (a440b62f + roundtrip-before-bulk-write
patch); rescale and spectra use the 2026-12-07 build (6bd38497 + the rescale changes, committed as f02fbd7d).
Setup: `reconnection_original.cfg` (Reconnection project, Harris sheet lambda = 72 km, B0 = 5.89 nT along x,
n = 1e7 m^-3 with a 0.2 background; 128 x 1 x 64 cells in x-z, dx = 14.4 km, periodic x, outflow z; v-mesh
+-340 km/s, 44^3 cells, sparse minValue 1e-15; t_max = 120, bulk files every 2.62 s, 46 files, dynamic dt).
vA = 40.6 km/s, B0 vA = 239 uV/m, 1/Omega_ci = 1.77 s. Same cfg in all runs except
`[io] system_write_distribution_compressed` and `[Asterix]` (max_order 33, tol 0.005 in all Hermite runs).
Slurm: 16 MPI tasks per node, -c 4 on carrington, -c 6 on ukko3; the spectra run used the Vlasiator-CI reservation.

| run (RUNS/RECONNECTION/...) | job | nodes | Asterix | walltime |
|---|---|---|---|---|
| reconnection_original  | 3262200 | carrington-[801-804]        | off | 2:13:15 |
| reconnection_roundtrip | 3262201 | carrington-[805-807,810]    | hermite_roundtrip (hybrid, no rescale) | 3:35:48 |
| reconnection_rescale   | 3357175 | ukko3-[801,803,807,809-811] | hermite_roundtrip + density rescale | 2:41:37 |
| reconnection_spectra   | 3357188 | carrington-[801,810]        | state, method HERMITE, compressed bulk output | 4:14:46 |

### Round-trip accuracy (difference from the original run)

Bulk file i of each run against file i of the original (output times equal to within 0.04 s). Mass: total mass /
the original's total mass in the same file - 1 (the z boundaries are open, so the original's mass is not constant).
rho, V, B, E, P: relative L2 norm over all cells of vg_rho, vg_v, vg_b_vol, vg_e_vol, vg_pressure, in %. Blocks:
at the write, just after the round trip.

| file (t) | run | mass | blocks / original | rho | V | B | E | P |
|---|---|---|---|---|---|---|---|---|
| 10 (26.2 s)  | hybrid         | -7.6e-4 | 0.78 | 0.30 | 0.33 | 0.05 | 2.3  | 0.20 |
| 10 (26.2 s)  | Cesaro+rescale | +3.4e-6 | 0.78 | 0.29 | 0.32 | 0.05 | 2.2  | 0.20 |
| 25 (65.5 s)  | hybrid         | -3.7e-3 | 0.86 | 1.36 | 1.56 | 0.51 | 9.2  | 1.48 |
| 25 (65.5 s)  | Cesaro+rescale | +3.5e-4 | 0.86 | 1.25 | 1.47 | 0.49 | 7.5  | 1.46 |
| 45 (117.9 s) | hybrid         | -4.1e-3 | 0.88 | 3.38 | 4.02 | 1.95 | 15.0 | 4.46 |
| 45 (117.9 s) | Cesaro+rescale | +1.9e-3 | 0.87 | 3.14 | 3.71 | 1.86 | 12.0 | 4.12 |

- No run blows up; both round-trip runs reach t = 120. The rescale lowers every error a little (E 12.0 % against
  15.0 % at t = 118 s); mass is not the main error here (hybrid -0.4 % at the end).
- Time step: both round-trip runs cut dt at t = 40 s (0.0439 -> 0.0365 s) and t = 57.7 s (-> 0.0312 s), 3391 steps
  against 2737. The limit is the spatial translation CFL (log: largest allowed dt {r} 0.0626 s at t = 0, 0.0521 s,
  then 0.0446 s): some cells keep blocks at ~1.4x higher |v|. At t = 120 the cells hold 2380-13103 blocks against
  4133-9897 in the original (total 0.93x). Part of the late error may come from the different dt; not separated.
- E components at t = 118 s, hybrid / Cesaro+rescale: Ex 24.7 / 17.2 %, Ey 22.1 / 18.8 %, Ez 14.5 / 11.5 %. In this
  x-z run Ez is the Hall field (bipolar across the sheet) and carries most of |E|; Ey is the out-of-plane
  reconnection field. Maps: `plots/reconnection/rec_E_f45.png`.
- Most of the Ey error is a slow -z drift of the round-trip plasma: Delta Ey = -Delta Vz Bx to within ~5 % in both
  inflow halves; mean Delta Vz = -15, -44, -89 m/s at files 15, 30, 45. It grows faster than linearly, so it is not a
  fixed kick per call (probably broken up-down symmetry amplified by the dynamics; not verified). The Ez difference
  looks like a small z shift of the sheet and the separatrices.
- Reconnection rate (`plots/reconnection/rec_rate.png`): reconnected flux Phi = A_O - A_X along the sheet centre
  (Bx = 0), rate Ey(X) - Ey(O) / B0 vA; it matches dPhi/dt to 0.0009 (Ey(O) ~ 0.008 B0 vA is not zero). One X-line,
  in the same cell in both runs. Original: 0.008-0.009 at t = 20-35 s, 0.0055-0.0075 at 40-80 s, rising to 0.012 at
  t = 118 s (still rising at the end). Cesaro+rescale is within 2-4 % up to t = 80 s and 19 % faster on average over
  80-118 s (0.0146 against 0.0118 at t = 118 s); Phi is 5.2 % larger at t = 118 s.

### Compression (spectra run vs original)

- du of the 46 bulk files: original 694.7 GB, spectra (`bulk_compressed.*`) 9.46 GB -> **73x**.
- VDF part only, summed over the 47 `(IO) INFO: Hermite VDF output` log lines (incl. initial-grid): coefficients
  9.46 GB vs dense block bytes 696.0 GB -> **73.6x**.
- Only the t = 0 state (initial-grid and bulk 0) converges below the cap: mean order 19.7, mean delta 0.0046 < tol,
  59.5 MB vs 12.05 GB -> 202x. From t = 2.6 s on 79 % of the cells sit at the cap (94-97 % from t = 5.3 s, the rest
  at order 4): 207.8 MB of coefficients per write (6,545 float32 per cell at the cap). The dense VDF grows from
  12.6 to 15.8 GB, so the ratio goes from 65x to 76x.
- Per-cell delta (HERMITEMETA): median 0.008, 0.010, 0.012, 0.019 at t = 2.6, 26, 66, 118 s; above tol 0.005 in
  79 % of the cells at t = 2.6 s and 97 % from t = 26 s; above 0.02 in 0, 9, 36, 48 % of the cells; largest 0.06-0.07
  from t = 66 s.
- Lower order cap (estimate, not run): with all cells at the cap and ~15 GB dense per write, cap 29 -> ~100x,
  25 -> ~155x, 21 -> ~250x, 20 -> ~300x, at a larger delta.
- The round-trip runs' own bulk files are 586 GB (both), 16 % less than the original (fewer blocks at the writes).

### Performance (phiprof_0.txt, average over processes)

Node counts differ (original and hybrid: 4 carrington; rescale: 6 ukko3; spectra: 2 carrington), so only the
original / hybrid pair is one to one.

| timer [s] | original | hybrid roundtrip | Cesaro+rescale | spectra |
|---|---|---|---|---|
| main (total)        | 7987  | 12940 | 9684  | 15280 |
| Propagate           | 7627  | 12470 | 9240  | 14830 |
| Velocity-space      | 3429  | 4276  | 2080  | 6834  |
| Spatial-space       | 3557  | 4333  | 2953  | 6979  |
| Hermite round trip  | -     | 3114 (45 calls, 69 s each) | 3188 (45 calls, 71 s each) | - |
| write-system        | 259.7 | 295.8 | 171.2 | 254.9 |
| velocityspaceIO     | 234.5 | 272.6 | 132.1 | 241.0 |
| hermite-transform   | -     | -     | -     | 204.9 (46 calls, 4.5 s each) |
| timesteps           | 2737  | 3391  | 3391  | 2737  |

- Spectra output costs 4.5 s per write for the forward transform on 2 nodes (1.3 % of the run).
- The round trip costs ~70 s per call: 24 % of the hybrid run and 33 % of the rescale run. Against the original on
  the same nodes, the hybrid run takes 4953 s more: 3114 s round trip plus ~1840 s for the 24 % more steps.
