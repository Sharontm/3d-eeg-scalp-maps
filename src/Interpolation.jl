"""
Interpolation.jl

Scalp-voltage interpolation shared by the 2-D and 3-D topoplots.

Two scientifically standard methods are provided:

  * Inverse Distance Weighting (IDW) -- the method already used by
    `topoplot_3d.jl`, generalised to accept any distance metric.
  * Gaussian-kernel (RBF) weighting -- a smoother alternative with a
    bandwidth parameter instead of a power exponent.

Both return the *exact* measured value when evaluated exactly at an
electrode location (distance < eps), and never fabricate data: if no
electrodes are supplied, they raise an error rather than returning a
placeholder value.
"""
module Interpolation

export InterpMethod, IDW, Gaussian,
       interpolate_value, angular_distance, euclidean_distance

abstract type InterpMethod end

"Inverse distance weighting with exponent `power`."
struct IDW <: InterpMethod
    power::Float64
end

"Gaussian RBF weighting with bandwidth `sigma` (same units as the distance)."
struct Gaussian <: InterpMethod
    sigma::Float64
end

"Great-circle (angular) distance between two unit vectors, in radians."
function angular_distance(a, b)
    return acos(clamp(a[1] * b[1] + a[2] * b[2] + a[3] * b[3], -1.0, 1.0))
end

"Ordinary Euclidean distance between two 2-D (or N-D) points."
euclidean_distance(a, b) = sqrt(sum((a[i] - b[i])^2 for i in eachindex(a)))

"""
    interpolate_value(method, point, points, values, distance_fn)

Estimate the value at `point` given known `values` at `points`, using
`method` (`IDW` or `Gaussian`) and `distance_fn(point, points[i])` as the
metric. `points` is any indexable collection of coordinate tuples/vectors.
"""
function interpolate_value(method::InterpMethod, point, points, values, distance_fn)
    n = length(values)
    n == 0 && error("interpolate_value: no electrode values supplied")

    distances = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        distances[i] = distance_fn(point, points[i])
    end

    nearest = argmin(distances)
    if distances[nearest] < 1e-8
        return values[nearest]
    end

    weights = _weights(method, distances)
    denom = sum(weights)
    if !isfinite(denom) || denom <= 0
        error("interpolate_value: degenerate weights (all electrodes at infinite distance?)")
    end
    return sum(weights .* values) / denom
end

_weights(m::IDW, distances) = 1.0 ./ (distances .^ m.power .+ 1e-12)
_weights(m::Gaussian, distances) = exp.(-(distances .^ 2) ./ (2 * m.sigma^2))

end # module
