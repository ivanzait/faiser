# Run notes

## Two-stream (TSI), 2026-12-01

Binary: `/home/ivanzait/proj/Vlasiator/vlasiator_hermite/vlasiator`, commit a440b62f + uncommitted
roundtrip-before-bulk-write patch (vlasiator.cpp, parameters.cpp), built 2026-11-30 16:39.
Setup: `two_stream_original.cfg` (MultiPeak, 256 x 1 x 1 cells, t_max = 60, 61 bulk files, v-mesh +-1200 km/s,
VDF in every cell). Same cfg in all three runs except `[io] system_write_distribution_compressed` and `[Asterix]`.
Slurm: 2 nodes, 32 MPI tasks x 2 threads (64 cores), 64 GB, all on carrington nodes
(AMD zen2, 64 cores, 514 GB, features c,amd,zen2,c8) via the Vlasiator-CI reservation.

| run (RUNS/...) | job | nodes | Asterix | walltime |
|---|---|---|---|---|
| two_stream_original          | 3260595 | carrington-[804-805] | off | 3:55 |
| two_stream_hermite_roundtrip | 3261184 | carrington-[801-802] | hermite_roundtrip, max_order 80, tol 0.003 | 42:50 |
| two_stream_hermite_spectra   | 3261793 | carrington-[801-802] | state, method HERMITE, compressed bulk output, max_order 80, tol 0.003 | 4:52 |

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
