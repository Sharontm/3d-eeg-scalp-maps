"""
Dashboard.jl

Assembles the interactive GLMakie dashboard window: dark theme, header,
sidebar controls, 2-D/3-D scalp topoplots, and the ERP waveform panel.
All panels are wired together with `Observable`s so a single state change
(time, electrode, condition, interpolation, ...) updates every affected
plot in place -- the window itself is built once in `run_dashboard()`.
"""
module Dashboard

using GLMakie
using Colors: RGB
using ..DataLoader
using ..ERPProcessing
using ..Interpolation
using ..Topoplot2D
using ..Topoplot3D

# =====================================================================
# Color palette (dark navy / purple accent, see assets/dashboard_reference.png)
# =====================================================================

const COL_BG       = RGBf(0.059, 0.067, 0.094)   # window background
const COL_PANEL     = RGBf(0.090, 0.102, 0.141)  # card background
const COL_PANEL_ALT = RGBf(0.078, 0.090, 0.125)  # sidebar background
const COL_STROKE    = RGBf(0.165, 0.180, 0.220)  # card borders
const COL_TEXT      = RGBf(0.953, 0.953, 0.965)  # primary text
const COL_MUTED     = RGBf(0.584, 0.608, 0.667)  # secondary text
const COL_PURPLE    = RGBf(0.545, 0.361, 0.965)  # accent (active controls)
const COL_PURPLE_DIM = RGBf(0.318, 0.231, 0.482)
const COL_WAVE      = RGBf(0.675, 0.455, 0.980)  # waveform line

const FONT_TITLE = 20
const FONT_SECTION = 13
const FONT_LABEL = 12
const FONT_MUTED = 11

# Number of discrete bands used for the categorical colormap mode (3-D surface
# shading, and both 2-D/3-D colorbars).
const N_COLOR_BINS = 8
# Bands used for "continuous" mode -- fine enough to read as a smooth gradient.
# Kept as a banded `cgrad` (like the categorical one) rather than a plain
# colormap, since swapping a Makie plot's colormap between banded and
# non-banded types at runtime raises an internal error; swapping between two
# banded gradients of different step counts does not.
const N_CONTINUOUS_BINS = 256

# =====================================================================
# Small layout helpers
# =====================================================================

"A GridLayout-backed rounded card: a Box background plus an inset content grid."
function card(fig_pos; color = COL_PANEL, inset = 14)
    Box(fig_pos; color = color, cornerradius = 14, strokewidth = 1, strokecolor = COL_STROKE)
    return GridLayout(fig_pos; alignmode = Outside(inset))
end

"Bold, slightly larger section heading used inside the sidebar."
section_label(pos, text) = Label(pos, text; fontsize = FONT_SECTION, color = COL_TEXT, font = :bold, halign = :left, tellwidth = false)

"Muted small caption text."
muted_label(pos, text; fontsize = FONT_MUTED) = Label(pos, text; fontsize = fontsize, color = COL_MUTED, halign = :left, tellwidth = false)

"Ordinary control label (e.g. above a dropdown)."
plain_label(pos, text) = Label(pos, text; fontsize = FONT_LABEL, color = COL_MUTED, halign = :left, tellwidth = false)

# =====================================================================
# Application state
# =====================================================================

"All reactive state driving the dashboard, gathered in one place."
struct AppState
    dataset::Observable{ERPDataset}
    condition_idx::Observable{Int}
    diff_wave::Observable{Bool}
    time_idx::Observable{Int}
    electrode::Observable{String}
    method_name::Observable{Symbol}   # :idw or :gaussian
    param::Observable{Float64}        # IDW power, or raw slider value mapped to sigma
    show_electrodes::Observable{Bool}
    show_labels::Observable{Bool}
    show_nose_ears::Observable{Bool}
    head_size::Observable{Float64}
    colormap_mode::Observable{Symbol}  # :continuous or :categorical
end

"Condition spec passed to ERPProcessing: either a single index, or a (a,b) difference pair."
condition_spec(d::ERPDataset, idx::Int, diff::Bool) = diff ? (1, 2) : idx

"Interpolation method object built from the UI's method name + slider value."
function build_method(name::Symbol, param::Float64)
    if name == :idw
        return IDW(param)
    else
        return Gaussian(clamp(param / 10, 0.03, 0.9))
    end
end

"Colormap for the voltage fields: a near-continuous `RdBu` gradient, or `N_COLOR_BINS` discrete bands of it."
function voltage_colormap(mode::Symbol)
    base = to_colormap(Reverse(:RdBu))
    n = mode == :categorical ? N_COLOR_BINS : N_CONTINUOUS_BINS
    return cgrad(base, n; categorical = true)
end

# =====================================================================
# Entry point
# =====================================================================

"""
    run_dashboard(; task = "P3", subject = 10, time_ms = 300.0, electrode = "Pz")

Build and display the full interactive dashboard window. `task`/`subject`
must be cached in `erp_data/` (see `DataLoader.discover_datasets`); the
function falls back to whatever dataset *is* available if the requested
one isn't found, so the app always starts with real data loaded.
"""
function run_dashboard(;
    task::AbstractString = "P3",
    subject::Integer = 10,
    time_ms::Real = 300.0,
    electrode::AbstractString = "Pz",
)
    GLMakie.activate!(inline = false)

    available = discover_datasets()
    isempty(available) && error(
        "No cached ERP CORE files found in erp_data/. Run down_erp_vscode.jl " *
        "with network access first.",
    )

    if !haskey(available, String(task)) || !(Int(subject) in available[String(task)])
        task = first(keys(available))
        subject = first(available[String(task)])
        @warn "Requested dataset not cached; falling back to task=$task, subject=$subject"
    end

    dataset0 = load_dataset(task, subject)
    electrode0 = electrode in dataset0.labels ? String(electrode) : first(dataset0.labels)
    time_idx0 = time_index_for(dataset0, time_ms)

    state = AppState(
        Observable(dataset0),
        Observable(1),
        Observable(false),
        Observable(time_idx0),
        Observable(electrode0),
        Observable(:idw),
        Observable(4.0),
        Observable(true),
        Observable(false),
        Observable(true),
        Observable(1.0),
        Observable(:continuous),
    )

    fig = Figure(size = (1600, 900), backgroundcolor = COL_BG)

    build_header!(fig[1, 1:2], state, available)
    build_sidebar!(fig[2, 1], state, available)
    build_main_content!(fig[2, 2], state)

    rowsize!(fig.layout, 1, Fixed(72))
    colsize!(fig.layout, 1, Fixed(300))

    screen = display(GLMakie.Screen(), fig)
    return fig, screen, state
end

# =====================================================================
# Header
# =====================================================================

function build_header!(fig_pos, state::AppState, available)
    Box(fig_pos; color = COL_PANEL, strokewidth = 0)
    gl = GridLayout(fig_pos; alignmode = Outside(0))

    title_gl = GridLayout(gl[1, 1]; alignmode = Outside(20, 0, 10, 10), tellheight = false, halign = :left)
    Label(title_gl[1, 1], "3D EEG Scalp Maps"; fontsize = FONT_TITLE, color = COL_TEXT, font = :bold, halign = :left)
    Label(title_gl[2, 1], "Interactive ERP Visualization with ERP CORE"; fontsize = FONT_LABEL, color = COL_MUTED, halign = :left)
    rowgap!(title_gl, 2)

    nav_gl = GridLayout(gl[1, 2]; alignmode = Outside(10, 20, 10, 10), halign = :right)
    viz_btn = Button(
        nav_gl[1, 1]; label = "Visualization", fontsize = FONT_LABEL,
        buttoncolor = COL_PURPLE, labelcolor = :white, buttoncolor_hover = COL_PURPLE,
        buttoncolor_active = COL_PURPLE, cornerradius = 8, strokewidth = 0,
        padding = (16, 16, 8, 8),
    )
    info_btn = Button(
        nav_gl[1, 2]; label = "Data Info", fontsize = FONT_LABEL,
        buttoncolor = COL_PANEL, labelcolor = COL_TEXT, buttoncolor_hover = COL_PANEL_ALT,
        cornerradius = 8, strokewidth = 0, padding = (16, 16, 8, 8),
    )
    about_btn = Button(
        nav_gl[1, 3]; label = "About", fontsize = FONT_LABEL,
        buttoncolor = COL_PANEL, labelcolor = COL_TEXT, buttoncolor_hover = COL_PANEL_ALT,
        cornerradius = 8, strokewidth = 0, padding = (16, 16, 8, 8),
    )
    colgap!(nav_gl, 10)
    colsize!(gl, 1, Relative(0.55))

    return fig_pos
end

# =====================================================================
# Sidebar
# =====================================================================

function build_sidebar!(fig_pos, state::AppState, available)
    gl = card(fig_pos; color = COL_PANEL_ALT, inset = 18)
    row = Ref(1)
    nextpos() = (p = gl[row[], 1]; row[] += 1; p)
    spacer!(h) = Box(nextpos(); color = :transparent, height = h, strokewidth = 0)

    tasks_available = collect(keys(available))

    # --- Dataset ---------------------------------------------------
    section_label(nextpos(), "Dataset")
    spacer!(6)

    plain_label(nextpos(), "Task / Experiment")
    task_menu = Menu(nextpos(), options = tasks_available, default = state.dataset[].task)
    if length(tasks_available) < 4
        missing_tasks = setdiff(("P3", "N2pc", "N170", "MMN"), tasks_available)
        if !isempty(missing_tasks)
            muted_label(nextpos(), "Not cached locally: $(join(missing_tasks, ", "))")
        end
    end
    spacer!(10)

    two_col = GridLayout(nextpos())
    plain_label(two_col[1, 1], "Subject")
    plain_label(two_col[1, 2], "Condition")
    subject_menu = Menu(two_col[2, 1], options = string.(available[state.dataset[].task]))
    condition_menu = Menu(two_col[2, 2], options = state.dataset[].condition_names)
    colgap!(two_col, 10)
    spacer!(10)

    diff_gl = GridLayout(nextpos())
    plain_label(diff_gl[1, 1], "Show Difference Wave")
    diff_toggle = Toggle(diff_gl[1, 2], active = false, framecolor_active = COL_PURPLE)
    spacer!(16)

    # --- Time --------------------------------------------------------
    section_label(nextpos(), "Time")
    spacer!(6)
    time_label_gl = GridLayout(nextpos())
    plain_label(time_label_gl[1, 1], "Time Point (ms)")
    time_value_label = Label(time_label_gl[1, 2], "$(round(state.dataset[].times[state.time_idx[]]; digits=1))";
        fontsize = FONT_LABEL, color = COL_PURPLE, font = :bold, halign = :right)
    time_slider = Slider(nextpos(), range = 1:length(state.dataset[].times), startvalue = state.time_idx[],
        color_active = COL_PURPLE, color_active_dimmed = COL_PURPLE_DIM)
    spacer!(16)

    # --- Interpolation -------------------------------------------------
    section_label(nextpos(), "Interpolation")
    spacer!(6)
    plain_label(nextpos(), "Method")
    method_menu = Menu(nextpos(), options = ["Inverse Distance Weighting (IDW)", "Gaussian (RBF)"])
    spacer!(10)
    power_label_gl = GridLayout(nextpos())
    power_name_label = plain_label(power_label_gl[1, 1], "Power (p)")
    power_value_label = Label(power_label_gl[1, 2], "4.0"; fontsize = FONT_LABEL, color = COL_PURPLE, font = :bold, halign = :right)
    power_slider = Slider(nextpos(), range = 1.0:0.5:8.0, startvalue = 4.0,
        color_active = COL_PURPLE, color_active_dimmed = COL_PURPLE_DIM)
    spacer!(16)

    # --- Head model ------------------------------------------------
    section_label(nextpos(), "Head Model")
    spacer!(6)
    plain_label(nextpos(), "Surface")
    surface_menu = Menu(nextpos(), options = ["Anatomical Head", "Simple Sphere"])
    spacer!(10)
    size_label_gl = GridLayout(nextpos())
    plain_label(size_label_gl[1, 1], "Head Size")
    size_value_label = Label(size_label_gl[1, 2], "100%"; fontsize = FONT_LABEL, color = COL_PURPLE, font = :bold, halign = :right)
    size_slider = Slider(nextpos(), range = 0.5:0.05:1.5, startvalue = 1.0,
        color_active = COL_PURPLE, color_active_dimmed = COL_PURPLE_DIM)
    spacer!(16)

    # --- Visualization toggles ---------------------------------------
    section_label(nextpos(), "Visualization")
    spacer!(6)
    elec_gl = GridLayout(nextpos())
    plain_label(elec_gl[1, 1], "Show Electrodes ($(state.dataset[].n_channels))")
    elec_check = Checkbox(elec_gl[1, 2], checked = true, checkboxcolor_checked = COL_PURPLE)
    spacer!(8)

    labels_gl = GridLayout(nextpos())
    plain_label(labels_gl[1, 1], "Show Labels")
    labels_check = Checkbox(labels_gl[1, 2], checked = false, checkboxcolor_checked = COL_PURPLE)
    spacer!(8)

    nose_gl = GridLayout(nextpos())
    plain_label(nose_gl[1, 1], "Show Nose && Ears")
    nose_check = Checkbox(nose_gl[1, 2], checked = true, checkboxcolor_checked = COL_PURPLE)
    spacer!(8)

    cmap_gl = GridLayout(nextpos())
    plain_label(cmap_gl[1, 1], "Categorical Colormap")
    cmap_toggle = Toggle(cmap_gl[1, 2], active = false, framecolor_active = COL_PURPLE)

    rowgap!(gl, 4)

    # --- Wiring --------------------------------------------------------
    # `Menu.options[] = ...` resets that menu's own selection to `nothing`/0 and
    # fires its `selection`/`i_selected` observables -- every handler below
    # that reacts to a selection guards against that reset (`=== nothing`,
    # `i > 0`) so re-populating one menu can't spuriously reload data using
    # a stale task/subject pairing.
    on(task_menu.selection) do t
        t === nothing && return
        subs = available[t]
        new_dataset = load_dataset(t, first(subs))
        state.dataset[] = new_dataset
        subject_menu.options[] = string.(subs)
        subject_menu.i_selected[] = 1
        condition_menu.options[] = new_dataset.condition_names
        condition_menu.i_selected[] = 1
        if !(state.electrode[] in new_dataset.labels)
            state.electrode[] = first(new_dataset.labels)
        end
        tmax = length(new_dataset.times)
        time_slider.range[] = 1:tmax
        new_idx = clamp(state.time_idx[], 1, tmax)
        set_close_to!(time_slider, new_idx)
    end

    on(subject_menu.selection) do s
        s === nothing && return
        new_dataset = load_dataset(state.dataset[].task, parse(Int, s))
        state.dataset[] = new_dataset
        if !(state.electrode[] in new_dataset.labels)
            state.electrode[] = first(new_dataset.labels)
        end
        tmax = length(new_dataset.times)
        time_slider.range[] = 1:tmax
        set_close_to!(time_slider, clamp(state.time_idx[], 1, tmax))
    end

    on(condition_menu.i_selected) do i
        i > 0 && (state.condition_idx[] = i)
    end

    on(diff_toggle.active) do active
        state.diff_wave[] = active
    end

    on(time_slider.value) do idx
        state.time_idx[] = idx
        time_value_label.text[] = "$(round(state.dataset[].times[idx]; digits=1))"
    end

    on(method_menu.i_selected) do i
        state.method_name[] = i == 1 ? :idw : :gaussian
        power_name_label.text[] = i == 1 ? "Power (p)" : "Bandwidth (σ)"
    end

    on(power_slider.value) do v
        state.param[] = v
        power_value_label.text[] = string(round(v; digits = 1))
    end

    # `surface_menu` and `nose_check` mirror the same boolean two ways; a guard
    # flag stops the cross-assignment below from recursing forever.
    syncing_head_model = Ref(false)
    on(surface_menu.i_selected) do i
        syncing_head_model[] && return
        i == 0 && return
        state.show_nose_ears[] = (i == 1)
        syncing_head_model[] = true
        nose_check.checked[] = (i == 1)
        syncing_head_model[] = false
    end

    on(size_slider.value) do v
        state.head_size[] = v
        size_value_label.text[] = "$(round(Int, v * 100))%"
    end

    on(elec_check.checked) do v
        state.show_electrodes[] = v
    end

    on(labels_check.checked) do v
        state.show_labels[] = v
    end

    on(nose_check.checked) do v
        syncing_head_model[] && return
        state.show_nose_ears[] = v
        syncing_head_model[] = true
        surface_menu.i_selected[] = v ? 1 : 2
        syncing_head_model[] = false
    end

    on(cmap_toggle.active) do active
        state.colormap_mode[] = active ? :categorical : :continuous
    end

    return gl
end

# =====================================================================
# Main content: 2D + 3D topoplots, ERP waveform, summary
# =====================================================================

function build_main_content!(fig_pos, state::AppState)
    gl = GridLayout(fig_pos; alignmode = Outside(12))

    top_gl = GridLayout(gl[1, 1])
    build_topoplot_2d!(top_gl[1, 1], state)
    build_topoplot_3d!(top_gl[1, 2], state)
    colgap!(top_gl, 12)

    bottom_gl = GridLayout(gl[2, 1])
    build_waveform_panel!(bottom_gl[1, 1], state)
    build_summary_panel!(bottom_gl[1, 2], state)
    colsize!(bottom_gl, 1, Relative(0.72))
    colgap!(bottom_gl, 12)

    rowsize!(gl, 1, Relative(0.60))
    rowsize!(gl, 2, Relative(0.40))
    rowgap!(gl, 12)
    colgap!(gl, 12)

    return gl
end

# Values at the current time/condition for every scalp channel.
function current_values(state::AppState)
    d = state.dataset[]
    cs = condition_spec(d, state.condition_idx[], state.diff_wave[])
    return scalp_values_at(d, state.time_idx[], cs)
end

function current_colorrange(values)
    m = maximum(abs, values)
    m = m == 0 ? 1.0 : m
    return (-m, m)
end

# --- 2-D topoplot ----------------------------------------------------

function build_topoplot_2d!(fig_pos, state::AppState)
    gl = card(fig_pos)
    Label(gl[1, 1], "2D Scalp Topoplot (Top View)"; fontsize = FONT_SECTION, color = COL_TEXT, font = :bold, halign = :left)

    ax = Axis(gl[2, 1]; aspect = DataAspect(), backgroundcolor = :transparent)
    hidedecorations!(ax)
    hidespines!(ax)

    d0 = state.dataset[]
    px0, py0 = electrode_polar_2d(d0)
    values0 = current_values(state)
    method0 = build_method(state.method_name[], state.param[])
    xs, ys, grid0 = voltage_grid(method0, px0, py0, values0)
    colorrange0 = current_colorrange(values0)

    grid_obs = Observable(grid0)
    colorrange_obs = Observable(colorrange0)
    colormap_obs = Observable{Any}(voltage_colormap(state.colormap_mode[]))
    elec_pos_obs = Observable(Point2f.(px0, py0))
    labels_obs = Observable(d0.labels)

    hm = heatmap!(ax, xs, ys, grid_obs; colormap = colormap_obs, colorrange = colorrange_obs, nan_color = :transparent)
    lines!(ax, head_outline(); color = COL_MUTED, linewidth = 2)
    poly!(ax, nose_outline(); color = COL_PANEL, strokecolor = COL_MUTED, strokewidth = 2)
    poly!(ax, left_ear_outline(); color = COL_PANEL, strokecolor = COL_MUTED, strokewidth = 2)
    poly!(ax, right_ear_outline(); color = COL_PANEL, strokecolor = COL_MUTED, strokewidth = 2)

    scatter!(ax, elec_pos_obs; color = :black, markersize = 9, strokecolor = :white, strokewidth = 0.5,
        visible = state.show_electrodes)
    text!(ax, elec_pos_obs; text = labels_obs, fontsize = 9, color = COL_TEXT, align = (:center, :bottom),
        offset = (0, 6), visible = state.show_labels)

    xlims!(ax, -0.75, 0.75)
    ylims!(ax, -0.78, 0.78)

    Colorbar(gl[3, 1]; vertical = false, colormap = colormap_obs, colorrange = colorrange_obs,
        label = "Voltage (μV)", labelcolor = COL_MUTED, ticklabelcolor = COL_MUTED,
        ticks = LinearTicks(9), size = 14)
    rowsize!(gl, 3, Fixed(50))

    time_caption = Label(gl[4, 1], ""; fontsize = FONT_MUTED, color = COL_MUTED, halign = :left, tellwidth = false)

    update! = function ()
        d = state.dataset[]
        values = current_values(state)
        px, py = electrode_polar_2d(d)
        method = build_method(state.method_name[], state.param[])
        _, _, newgrid = voltage_grid(method, px, py, values)
        grid_obs[] = newgrid
        colorrange_obs[] = current_colorrange(values)
        colormap_obs[] = voltage_colormap(state.colormap_mode[])
        elec_pos_obs[] = Point2f.(px, py)
        labels_obs[] = d.labels
        t = d.times[state.time_idx[]]
        cond_text = state.diff_wave[] ? "Difference ($(d.condition_names[1]) - $(d.condition_names[2]))" :
                    d.condition_names[state.condition_idx[]]
        time_caption.text[] = "$(d.task) - subject $(d.subject) | $cond_text | $(round(t; digits=1)) ms"
    end
    update!()

    for obs in (state.dataset, state.condition_idx, state.diff_wave, state.time_idx,
                state.method_name, state.param, state.colormap_mode)
        on(_ -> update!(), obs)
    end

    return gl
end

# --- 3-D topoplot ------------------------------------------------------

function build_topoplot_3d!(fig_pos, state::AppState)
    gl = card(fig_pos)
    header_gl = GridLayout(gl[1, 1])
    Label(header_gl[1, 1], "3D Scalp Topoplot (Interactive)"; fontsize = FONT_SECTION, color = COL_TEXT, font = :bold, halign = :left)
    reset_btn = Button(header_gl[1, 2], label = "Reset View", fontsize = FONT_MUTED,
        buttoncolor = COL_PANEL_ALT, labelcolor = COL_TEXT, cornerradius = 6, strokewidth = 0,
        padding = (10, 10, 4, 4), halign = :right)
    colsize!(header_gl, 1, Relative(0.7))

    ax = Axis3(gl[2, 1]; aspect = :data, viewmode = :fit, azimuth = 1.0, elevation = 0.5,
        backgroundcolor = :transparent)
    hidedecorations!(ax)
    hidespines!(ax)

    d0 = state.dataset[]
    ux0, uy0, uz0 = electrode_positions_3d(d0)
    etheta0, ephi0 = electrode_angles(ux0, uy0, uz0)
    point_fn0 = state.show_nose_ears[] ? head_point : sphere_point
    theta_g, phi_g, X0, Y0, Z0 = build_head_grid(point_fn0; scale = state.head_size[])
    values0 = current_values(state)
    method0 = build_method(state.method_name[], state.param[])
    colorrange0 = current_colorrange(values0)
    categorical0 = state.colormap_mode[] == :categorical
    colors0 = surface_colors(method0, ux0, uy0, uz0, values0, theta_g, phi_g;
        colorrange = colorrange0, categorical = categorical0, n_bins = N_COLOR_BINS)
    ex0, ey0, ez0 = electrode_surface_positions(etheta0, ephi0, point_fn0; scale = state.head_size[])

    X_obs = Observable(X0); Y_obs = Observable(Y0); Z_obs = Observable(Z0)
    colors_obs = Observable(colors0)
    colorrange_obs = Observable(colorrange0)
    colormap_obs = Observable{Any}(voltage_colormap(state.colormap_mode[]))
    elec3_obs = Observable(Point3f.(ex0, ey0, ez0))
    labels_obs = Observable(d0.labels)

    surface!(ax, X_obs, Y_obs, Z_obs; color = colors_obs, shading = NoShading)
    scatter!(ax, elec3_obs; color = :black, markersize = 8, strokecolor = :white, strokewidth = 0.5,
        visible = state.show_electrodes)
    text!(ax, elec3_obs; text = labels_obs, fontsize = 9, color = COL_TEXT, visible = state.show_labels)

    Colorbar(gl[3, 1]; vertical = false, colormap = colormap_obs, colorrange = colorrange_obs,
        label = "Voltage (μV)", labelcolor = COL_MUTED, ticklabelcolor = COL_MUTED,
        ticks = LinearTicks(9), size = 14)
    rowsize!(gl, 3, Fixed(50))

    default_azimuth, default_elevation = 1.0, 0.5
    on(reset_btn.clicks) do _
        ax.azimuth[] = default_azimuth
        ax.elevation[] = default_elevation
    end

    update! = function ()
        d = state.dataset[]
        ux, uy, uz = electrode_positions_3d(d)
        etheta, ephi = electrode_angles(ux, uy, uz)
        point_fn = state.show_nose_ears[] ? head_point : sphere_point
        tg, pg, X, Y, Z = build_head_grid(point_fn; scale = state.head_size[])
        values = current_values(state)
        method = build_method(state.method_name[], state.param[])
        cr = current_colorrange(values)
        categorical = state.colormap_mode[] == :categorical
        colors = surface_colors(method, ux, uy, uz, values, tg, pg;
            colorrange = cr, categorical = categorical, n_bins = N_COLOR_BINS)
        ex, ey, ez = electrode_surface_positions(etheta, ephi, point_fn; scale = state.head_size[])

        X_obs[] = X; Y_obs[] = Y; Z_obs[] = Z
        colors_obs[] = colors
        colorrange_obs[] = cr
        colormap_obs[] = voltage_colormap(state.colormap_mode[])
        elec3_obs[] = Point3f.(ex, ey, ez)
        labels_obs[] = d.labels
    end
    update!()

    for obs in (state.dataset, state.condition_idx, state.diff_wave, state.time_idx,
                state.method_name, state.param, state.show_nose_ears, state.head_size,
                state.colormap_mode)
        on(_ -> update!(), obs)
    end

    return gl
end

# --- ERP waveform panel -------------------------------------------------

function build_waveform_panel!(fig_pos, state::AppState)
    gl = card(fig_pos)
    header_gl = GridLayout(gl[1, 1])
    Label(header_gl[1, 1], "ERP Waveform (Selected Electrode)"; fontsize = FONT_SECTION, color = COL_TEXT, font = :bold, halign = :left)
    d0 = state.dataset[]
    elec_menu = Menu(header_gl[1, 2], options = d0.labels, default = state.electrode[], halign = :right)
    colsize!(header_gl, 1, Relative(0.65))

    ax = Axis(gl[2, 1]; xlabel = "Time (ms)", ylabel = "Voltage (μV)",
        backgroundcolor = :transparent, xlabelcolor = COL_MUTED, ylabelcolor = COL_MUTED,
        xticklabelcolor = COL_MUTED, yticklabelcolor = COL_MUTED,
        xgridcolor = (COL_STROKE, 0.5), ygridcolor = (COL_STROKE, 0.5),
        bottomspinecolor = COL_STROKE, leftspinecolor = COL_STROKE,
        topspinevisible = false, rightspinevisible = false)

    cs0 = condition_spec(d0, state.condition_idx[], state.diff_wave[])
    wf0 = waveform_for(d0, state.electrode[], cs0)
    t_ms0 = d0.times[state.time_idx[]]
    v0 = wf0[state.time_idx[]]

    wave_obs = Observable(Point2f.(d0.times, wf0))
    time_line_obs = Observable([t_ms0])
    marker_obs = Observable(Point2f(t_ms0, v0))

    lines!(ax, wave_obs; color = COL_WAVE, linewidth = 2.5)
    vlines!(ax, time_line_obs; color = COL_MUTED, linewidth = 1.5, linestyle = :dash)
    scatter!(ax, marker_obs; color = COL_PURPLE, markersize = 14, strokecolor = :white, strokewidth = 1.5)

    on(elec_menu.selection) do e
        e === nothing && return
        state.electrode[] = e
    end

    update! = function ()
        d = state.dataset[]
        if elec_menu.options[] != d.labels
            elec_menu.options[] = d.labels
        end
        if !(state.electrode[] in d.labels)
            state.electrode[] = first(d.labels)
        end
        elec_idx = findfirst(==(state.electrode[]), d.labels)
        elec_idx !== nothing && elec_menu.i_selected[] != elec_idx && (elec_menu.i_selected[] = elec_idx)
        cs = condition_spec(d, state.condition_idx[], state.diff_wave[])
        wf = waveform_for(d, state.electrode[], cs)
        wave_obs[] = Point2f.(d.times, wf)
        t_ms = d.times[state.time_idx[]]
        v = wf[state.time_idx[]]
        time_line_obs[] = [t_ms]
        marker_obs[] = Point2f(t_ms, v)
        autolimits!(ax)
    end
    update!()

    for obs in (state.dataset, state.condition_idx, state.diff_wave, state.time_idx, state.electrode)
        on(_ -> update!(), obs)
    end

    return gl
end

# --- Summary info panel --------------------------------------------------

function build_summary_panel!(fig_pos, state::AppState)
    gl = card(fig_pos; color = COL_PANEL_ALT)

    d0 = state.dataset[]
    cs0 = condition_spec(d0, state.condition_idx[], state.diff_wave[])
    v0 = voltage_at(d0, state.electrode[], state.time_idx[], cs0)

    value_text = Observable("$(v0 >= 0 ? "+" : "")$(round(v0; digits = 2)) μV")
    elec_text = Observable("Electrode: $(state.electrode[])")
    cond_text = Observable("Condition: $(d0.condition_names[state.condition_idx[]])")
    subj_text = Observable("Subject: $(d0.subject)")
    task_text = Observable("Task: $(d0.task)")

    Label(gl[1, 1], "Value at Selected Time"; fontsize = FONT_MUTED, color = COL_MUTED, halign = :left, tellwidth = false)
    Label(gl[2, 1], value_text; fontsize = 26, color = COL_PURPLE, font = :bold, halign = :left, tellwidth = false)
    Label(gl[3, 1], elec_text; fontsize = FONT_LABEL, color = COL_TEXT, halign = :left, tellwidth = false)
    Label(gl[4, 1], cond_text; fontsize = FONT_LABEL, color = COL_TEXT, halign = :left, tellwidth = false)
    Label(gl[5, 1], subj_text; fontsize = FONT_LABEL, color = COL_TEXT, halign = :left, tellwidth = false)
    Label(gl[6, 1], task_text; fontsize = FONT_LABEL, color = COL_TEXT, halign = :left, tellwidth = false)
    rowgap!(gl, 4)

    update! = function ()
        d = state.dataset[]
        cs = condition_spec(d, state.condition_idx[], state.diff_wave[])
        v = voltage_at(d, state.electrode[], state.time_idx[], cs)
        value_text[] = "$(v >= 0 ? "+" : "")$(round(v; digits = 2)) μV"
        elec_text[] = "Electrode: $(state.electrode[])"
        cond_text[] = state.diff_wave[] ?
            "Condition: Diff. ($(d.condition_names[1]) - $(d.condition_names[2]))" :
            "Condition: $(d.condition_names[state.condition_idx[]])"
        subj_text[] = "Subject: $(d.subject)"
        task_text[] = "Task: $(d.task)"
    end
    update!()

    for obs in (state.dataset, state.condition_idx, state.diff_wave, state.time_idx, state.electrode)
        on(_ -> update!(), obs)
    end

    return gl
end

end # module
