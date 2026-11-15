# 3D EEG Scalp Maps

An interactive GLMakie desktop dashboard for exploring real ERP CORE
event-related potential (ERP) data: a 2-D top-down scalp topoplot, an
interactive 3-D scalp topoplot on an anatomical head surface, and an ERP
waveform panel, all driven by the same underlying measurement and kept in
sync through Makie `Observable`s.

![Dashboard](assets/dashboard_reference.png)

## Installation

```sh
julia --project=. -e 'import Pkg; Pkg.instantiate()'
```

This resolves the packages already pinned in `Project.toml`/`Manifest.toml`
(GLMakie, MAT, ColorSchemes, GeometryBasics, ...). No new top-level
dependencies were introduced beyond what the existing scripts already used,
except for `ColorSchemes`, `Colors`, and `GeometryBasics`, which were already
present transitively and only needed to be promoted to direct dependencies.

## Running

```sh
julia --project=. main.jl
```

This opens a native GLMakie window (~1600x900) with the full dashboard,
defaulting to task **P3**, subject **10**, condition **"Rare, Correct"**, at
**300 ms**, electrode **Pz** -- matching the only dataset cached in
`erp_data/` in this repository.

## Data availability

Only `erp_data/erpcore_10_P3.erp` is cached in this repository (no network
access was available while building this dashboard, so no further ERP CORE
files could be downloaded). `DataLoader.discover_datasets()` scans
`erp_data/` at startup and only enables tasks/subjects it actually finds a
file for -- the sidebar's Task dropdown shows a "Not cached locally: ..."
note for the other ERP CORE tasks, and the Subject dropdown only lists
subject 10.

To add more data, run the existing download script with network access:

```sh
julia --project=. down_erp_vscode.jl   # edit `task`/`subject` at the top first
```

and drop the resulting `erp_data/erpcore_<subject>_<task>.erp` file in place
(or point `cache_dir` at `erp_data/`). The dashboard picks up any correctly
named file automatically on the next launch -- no code changes needed.

The cached P3 file *does* contain two real, distinct conditions ("Rare,
Correct" and "Frequent, Correct"), so the Condition dropdown and the
Difference Wave toggle are both fully functional with real data, not just
cosmetic.

## Architecture

```
src/
  DataLoader.jl     Discovers & loads ERP CORE .erp (MAT) files into a plain
                     ERPDataset struct: labels, 3-D/2-D electrode positions,
                     times, srate, bindata (channel x time x condition).
  Interpolation.jl   Generic IDW / Gaussian-RBF interpolation over any metric
                     (angular distance for the sphere, Euclidean for the disc).
  ERPProcessing.jl   Pulls waveforms / single voltages / scalp-value vectors
                     out of an ERPDataset, including difference waves.
  Topoplot2D.jl      Head outline/nose/ears geometry + masked voltage grid
                     for the 2-D disc (EEGLAB polar electrode projection).
  Topoplot3D.jl      Anatomical head mesh (adapted from eeg_head_3d.jl's
                     head_point), electrode-to-surface projection, and
                     per-vertex voltage coloring that fades to a neutral
                     skin tone outside the actual EEG cap coverage.
  Dashboard.jl       Builds the GLMakie Figure: header, sidebar, 2-D/3-D
                     panels, waveform panel, summary panel, and all the
                     Observable wiring between them.
main.jl              Entry point: loads the modules, calls
                     Dashboard.run_dashboard(), keeps the window open.
```

`down_erp_vscode.jl`, `eeg_head_3d.jl`, and `topoplot_3d.jl` (the original
scripts) are left untouched and still run standalone -- the dashboard reuses
their core ideas (IDW on angular distance, the anatomical `head_point`
parameterisation with nose/ears) rather than replacing them.

### Reactivity

A single `AppState` struct (in `Dashboard.jl`) holds every piece of UI state
as an `Observable` (dataset, condition, time index, electrode, interpolation
method/parameter, head model settings, visibility toggles). Each panel
registers `on(...)` listeners on the subset of `state` fields it depends on
and mutates its existing plot objects in place (`heatmap.color[] = ...`,
`scatter.positions[] = ...`, etc.) -- nothing is torn down and rebuilt on a
control change, including when switching task/subject, which reloads the
`.erp` file and propagates through every panel via `state.dataset`.

### Scientific choices worth noting

- **2-D positions** use the EEGLAB `theta`/`radius` polar fields straight out
  of the `.erp` file (the same coordinate system `down_erp_vscode.jl`'s
  `plot_topoplot!` call relies on implicitly), not an ad-hoc projection.
- **3-D positions** use the normalized `X`/`Y`/`Z` head-coordinate electrode
  positions, converted to spherical angles -- the same approach
  `eeg_head_3d.jl`/`topoplot_3d.jl` already used.
- **Interpolation never extrapolates past the EEG cap** on the 3-D head: the
  colored region is bounded by the maximum electrode polar angle (plus a
  small margin), blending smoothly to a neutral skin tone below it, so
  voltage is never implied over anatomy (face, jaw, neck) that no electrode
  actually measured.
- **Color normalization is shared**: both topoplots and both colorbars use
  the same symmetric `(-max|v|, max|v|)` range and the same (reversed) `RdBu`
  colormap, so a given color means the same voltage in both views. `RdBu` is
  reversed from its ColorSchemes.jl default so that positive = red / negative
  = blue, matching standard ERP plotting convention (and the reference image)
  rather than ColorSchemes' default red=low/blue=high.
- **Electrode markers are always black dots**, deliberately not colored by
  voltage, so the discrete measured locations stay visually distinct from
  the continuous interpolated field.
- **Difference waves** are a real point-by-point subtraction of the two
  cached conditions ("Rare, Correct" minus "Frequent, Correct"), computed
  from real per-condition `bindata`, not synthesized.

## Features implemented

- Dark navy/charcoal theme with purple accent controls, modeled on
  `assets/dashboard_reference.png`.
- Header with title/subtitle and "Visualization"/"Data Info"/"About" buttons
  ("Data Info" prints dataset metadata, "About" prints a short description,
  to the Julia console -- there is only one page of visualization, so these
  do not swap out the layout).
- Sidebar: Task/Subject/Condition dropdowns (populated from what's actually
  cached), Difference Wave toggle, a time slider snapped to the dataset's
  real sampling points with a live ms readout, interpolation method
  (IDW/Gaussian) with an adjustable power/bandwidth slider, head surface
  (anatomical/sphere) with a size slider, and Show Electrodes/Labels/Nose &
  Ears checkboxes.
- 2-D topoplot: head outline, nose, ears, masked IDW/Gaussian voltage grid,
  electrode markers + optional labels, colorbar, live caption.
- 3-D topoplot: anatomical head (nose/ears) or plain sphere, interactive
  GLMakie rotation/zoom (native `Axis3` camera controls), electrode markers
  + optional labels, colorbar, a "Reset View" button.
- ERP waveform panel: real voltage-vs-time trace for the selected electrode,
  dashed marker at the selected time, highlighted point, electrode dropdown.
- Summary panel: live electrode/condition/subject/task/voltage readout.
- Every control above is wired through `Observable`s and was exercised
  programmatically (see Testing) to confirm it updates the right plots.

## Testing and verification performed

This environment has no way to drive real mouse clicks/drags against a
native GLMakie window, so verification was done by:

1. Loading every module and the real cached `.erp` file directly, checking
   electrode counts, condition names, time range, and spot-checking
   computed voltages against the raw `bindata` array.
2. Building the full dashboard (`Dashboard.run_dashboard()`) and rendering
   it to PNG (`save(path, fig)`) to visually confirm layout, colors, and
   initial values (including fixing an inverted colormap this way).
3. Setting every `AppState` `Observable` programmatically (time index,
   condition, difference-wave toggle, electrode, interpolation
   method/parameter, head surface/size) and re-rendering after each change,
   confirming the 2-D plot, 3-D plot, waveform, and summary panel all
   updated with correct, mutually consistent values.
4. Exercising the task-switch/subject-switch dataset-reload code path and
   the "requested dataset not cached" fallback path.
5. Specifically testing (with plain `Observable`s, then with the real
   `Menu`/`Checkbox` widgets) that the two-way sync between the "Surface"
   dropdown and the "Show Nose & Ears" checkbox does not recurse infinitely
   -- an earlier version of this wiring did, and was fixed with a
   re-entrancy guard before being included here.
6. Running the documented entry point, `julia --project=. main.jl`, end to
   end and confirming it opens the window and blocks on it as intended.

**Not verified** (no way to do so in this environment): actually dragging a
slider or rotating the 3-D view with a mouse in a live window, and anything
about how all this looks/feels on a different screen resolution. The
underlying mechanism for both (the `Slider`/`Axis3` Makie widgets and the
`Observable` wiring) was exercised programmatically as described above, but
a human should still click around once before presenting this.

## Known limitations

- Only one subject (10) and one task (P3) are cached, so the dashboard
  cannot currently demonstrate switching between tasks or subjects with
  real data -- the code path exists and was tested as far as possible
  without a second file (see Testing, item 4), but it needs a real second
  `.erp` file to be exercised end to end.
- N170, N2pc, and MMN remain selectable in principle but are not enabled
  because no data for them is cached (see "Data availability" above).
- "Data Info" and "About" are console printouts rather than an in-app page
  swap, to keep the single-page reactive layout simple.
