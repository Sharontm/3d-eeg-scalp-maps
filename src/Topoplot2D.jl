"""
Topoplot2D.jl

Builds the data needed to draw a classic top-down 2-D scalp topoplot:
a head outline with nose/ears, electrode marker positions (standard
EEGLAB polar projection, see `DataLoader.electrode_polar_2d`), and an
interpolated voltage grid masked to the head disc.

This replaces the UnfoldMakie-based plot in `down_erp_vscode.jl` with a
self-contained implementation so every element (grid, mask, nose, ears,
electrode markers/labels) can be driven independently by `Observable`s in
the dashboard without rebuilding the plot.
"""
module Topoplot2D

using GeometryBasics: Point2f
using ..Interpolation: InterpMethod, interpolate_value, euclidean_distance

export HEAD_RADIUS, head_outline, nose_outline, left_ear_outline,
       right_ear_outline, voltage_grid

"Nominal head-disc radius used for the 2-D plot (head units, Cz = 0)."
const HEAD_RADIUS = 0.6

"Closed polygon tracing the head circle."
function head_outline(; r = HEAD_RADIUS, n = 128)
    return [Point2f(r * sin(t), r * cos(t)) for t in range(0, 2pi; length = n)]
end

"Small triangle marking the nose, at the top of the plot (+y)."
function nose_outline(; r = HEAD_RADIUS)
    w = 0.07 * r
    h = 0.09 * r
    return [Point2f(-w, r), Point2f(0.0, r + h), Point2f(w, r)]
end

"Bump marking the left ear (-x side, matches `electrode_polar_2d`'s sign)."
function left_ear_outline(; r = HEAD_RADIUS)
    w = 0.06 * r
    h = 0.18 * r
    return [Point2f(-r, h), Point2f(-r - w, h * 0.4), Point2f(-r - w, -h * 0.4), Point2f(-r, -h)]
end

"Bump marking the right ear (+x side)."
function right_ear_outline(; r = HEAD_RADIUS)
    w = 0.06 * r
    h = 0.18 * r
    return [Point2f(r, h), Point2f(r + w, h * 0.4), Point2f(r + w, -h * 0.4), Point2f(r, -h)]
end

"""
    voltage_grid(method, electrode_x, electrode_y, values; resolution, r)

Interpolate `values` over a `resolution x resolution` grid spanning
`[-r, r]^2`, using `method` (an `Interpolation.InterpMethod`). Grid
points farther than `r` from the origin are set to `NaN` so the heatmap
only paints inside the head circle -- Makie skips `NaN` cells.

Returns `(xs, ys, grid)` where `grid[i, j]` corresponds to `(xs[i], ys[j])`.
"""
function voltage_grid(
    method::InterpMethod,
    electrode_x::AbstractVector,
    electrode_y::AbstractVector,
    values::AbstractVector;
    resolution::Integer = 200,
    r::Real = HEAD_RADIUS,
)
    n = length(values)
    n == length(electrode_x) == length(electrode_y) ||
        error("voltage_grid: electrode_x, electrode_y, and values must have equal length")

    points = [(electrode_x[i], electrode_y[i]) for i in 1:n]

    xs = range(-r, r; length = resolution)
    ys = range(-r, r; length = resolution)
    grid = Matrix{Float64}(undef, resolution, resolution)

    @inbounds for (i, xv) in enumerate(xs), (j, yv) in enumerate(ys)
        if xv^2 + yv^2 > r^2
            grid[i, j] = NaN
        else
            grid[i, j] = interpolate_value(method, (xv, yv), points, values, euclidean_distance)
        end
    end

    return xs, ys, grid
end

end # module
