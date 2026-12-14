# Recycling-plane inflow smoke tests

Three short input files for the recycling-plane inflow capability (see
`Docs/sphinx/manual/LMeXControls.rst` § "Recycling-plane inflow"), each a
10-step, 128x32, 4-rank variant of the base `eb_bfs.inp` case, registered
as CTest entries in `Tests/CMakeLists.txt`.

## Tests

| Input file | What it exercises | Notes |
|---|---|---|
| `eb_bfs_recycle_basic.inp` | Happy path: plane at `x = 0.03`, no warmup, cumulative mean. | Snapshot, mean update, and `fillFromRecyclingPlane` ParallelAdd onto the lo face. |
| `eb_bfs_recycle_full.inp` | Full mode (`peleLM.recycling_mode = full`), on top of `eb_bfs_recycle_basic.inp` (included with `FILE =`). | The full-profile injection and the bulk flux controller. |
| `eb_bfs_recycle_amr.inp` | AMR regrid: `max_level = 1` with a static refinement box over the recycling plane and `num_init_iter = 1`; the running mean over a window (`inlet_plane_avg_window = 1.0e-4`). | Exercises `buildRecyclingPlaneStorage` across regrids, the coarse → fine `InterpFromCoarseLevel` slab interpolation, the `m_recyclingNeedsRebuild` hooks in `MakeNewLevelFromCoarse` / `RemakeLevel` / `ClearLevel`, and the EMA branch (`α = min(1, dt/window)` rather than the cumulative `1/n`). |

`eb_bfs_recycle_basic` and `eb_bfs_recycle_full` check that their runs stay
finite and physical (the `bounds` check) and that a restart from step 5
matches the unbroken run exactly (the `restart` check).
`eb_bfs_recycle_amr` has no bounds check yet: with the refined box, Y(CH4)
undershoots to about -1e-6 in 10 steps, with or without recycling.

Earlier off, warmup and window variants were dropped: per-test coverage
showed they reach no code that these three (and `eb_bfs_pp`) do not. With
`peleLM.use_inlet_from_plane = 0`, or a warmup longer than the run
(`inlet_plane_warmup_steps`), the run is identical to the base case.

## Running

Build the case in this directory the usual way (`make TPL && make`),
then invoke any of the inputs directly, e.g.

```
mpiexec -n 4 ./PeleLMeX2d.gnu.MPI.ex eb_bfs_recycle_basic.inp
```

A restart reproduces the unbroken run exactly: the checkpoint carries the
running mean and the fluctuation the next step injects. ctest's restart
checks on `basic` and `full` compare the two; to do it by hand:

```
mpiexec -n 4 ./PeleLMeX2d.gnu.MPI.ex eb_bfs_recycle_basic.inp \
    amr.max_step=10 amr.check_file=chk amr.check_int=5 amr.plot_int=10
mpiexec -n 4 ./PeleLMeX2d.gnu.MPI.ex eb_bfs_recycle_basic.inp \
    amr.restart=chk00005 amr.max_step=10 amr.check_int=-1 \
    amr.plot_file=rst amr.plot_int=10
fcompare plt00010 rst00010
```

## Note on the AMR variant

The base `eb_bfs.inp` uses `peleLM.num_init_iter = 3`. At `max_level = 1`
on this geometry, three successive initial pressure iterations drive the
MAC projection divergent before the first real step (independent of the
recycling code — the same failure reproduces with
`use_inlet_from_plane = 0`). The AMR test therefore overrides
`num_init_iter = 1` and uses a static refinement box clear of the EB,
which is enough to exercise every recycling-plane regrid hook.
