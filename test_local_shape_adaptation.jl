module LocalShapeAdaptation
using FileIO, MeshIO, GeometryBasics
using LinearAlgebra, Statistics, DelimitedFiles, NearestNeighbors, TOML, Printf

const ROOT = @__DIR__
const SCENARIOS = ("larger_10pct", "wider_15pct", "longer_12pct", "smooth_asymmetry")

function load_data()
    epath = joinpath(ROOT, "electrodes_on_sculpt_CANDIDATES.csv")
    rpath = joinpath(ROOT, "registration_scalp_refined.toml")
    mpath = joinpath(ROOT, "head_model", "realistic_head.stl")
    for path in (epath, rpath, mpath)
        isfile(path) || error("Missing file: $path")
    end
    rows, _ = readdlm(epath, ',', Any, '\n'; header=true)
    labels = strip.(string.(rows[:, 1]))
    E = permutedims(Float64.(rows[:, 2:4]))
    arows = TOML.parsefile(rpath)["affine_4x4_rows"]
    A = [Float64(arows[i][j]) for i in 1:4, j in 1:4]
    R = A[1:3, 1:3]
    t = A[1:3, 4]
    head = FileIO.load(mpath)
    verts = GeometryBasics.coordinates(head)
    n = length(verts)
    stride = max(1, cld(n, 200_000))
    indices = 1:stride:n
    V = Matrix{Float64}(undef, 3, length(indices))
    for (j, i) in enumerate(indices)
        v = verts[i]
        V[:, j] = R * Float64[v[1], v[2], v[3]] + t
    end
    return labels, E, V, n
end

# TEST ONLY: never called from estimation functions.
function deform(P, center, scenario)
    X = P .- reshape(center, 3, 1)
    if scenario == "larger_10pct"
        return reshape(center, 3, 1) .+ 1.10 .* X
    elseif scenario == "wider_15pct"
        return reshape(center, 3, 1) .+ reshape([1.15, 1.0, 1.0], 3, 1) .* X
    elseif scenario == "longer_12pct"
        return reshape(center, 3, 1) .+ reshape([1.0, 1.12, 1.0], 3, 1) .* X
    elseif scenario == "smooth_asymmetry"
        Q = copy(P)
        for i in axes(P, 2)
            x, y, z = X[:, i]
            cap = 1 / (1 + exp(-clamp(z / 15, -30, 30)))
            Q[1, i] += 7 * cap * tanh(y / 65)
            Q[2, i] += 5 * cap * tanh(x / 65)
            Q[3, i] += 3 * cap * (x / 90)^2
        end
        return Q
    end
    error("Unknown scenario")
end

function axis_fit(src, target)
    ms = vec(mean(src; dims=2)); mt = vec(mean(target; dims=2))
    ss = vec(std(src; dims=2, corrected=false))
    st = vec(std(target; dims=2, corrected=false))
    minimum(ss) > 1e-8 || error("Degenerate source head")
    return ms, mt, st ./ ss
end

function axis_transform(P, ms, mt, scale)
    return reshape(mt, 3, 1) .+
           reshape(scale, 3, 1) .* (P .- reshape(ms, 3, 1))
end

# Build a direction -> radial distance lookup. Only geometry is used.
# Direction bins in a KDTree use CHORD distance on the unit sphere.
function radial_lookup(points, center)
    dirs = Matrix{Float64}(undef, 3, size(points, 2))
    radii = Vector{Float64}(undef, size(points, 2))
    for j in axes(points, 2)
        v = points[:, j] .- center
        r = norm(v)
        radii[j] = r
        dirs[:, j] .= v ./ max(r, 1e-12)
    end
    return KDTree(dirs), radii
end

# Local weighted mean radial extent using nearest angular sample directions.
# A top-percentile radius helps represent the external surface rather than
# interior-facing folds but is still an approximation, not ray-mesh intersection.
function local_radius(tree, radii, unit_direction; k=80)
    idxs, chord = knn(tree, unit_direction, min(k, length(radii)), true)
    # Reject far-away directional matches so this cannot silently bridge gaps.
    maximum(chord) < 0.30 || return NaN
    weights = 1.0 ./ (chord .+ 0.015).^2
    return sum(weights .* radii[idxs]) / sum(weights)
end

function local_radial_correct(predicted, base_head, target_head, target_center)
    # Compare local radial profiles AFTER the affine transformation.
    tree0, radii0 = radial_lookup(base_head, target_center)
    tree1, radii1 = radial_lookup(target_head, target_center)
    corrected = copy(predicted)
    for j in axes(predicted, 2)
        vec0 = predicted[:, j] .- target_center
        r = norm(vec0)
        r > 1e-8 || continue
        direction = vec0 ./ r
        old_radius = local_radius(tree0, radii0, direction)
        new_radius = local_radius(tree1, radii1, direction)
        if isfinite(old_radius) && isfinite(new_radius)
            # Bound adjustment to prevent extreme shifts near folds / face.
            delta = clamp(new_radius - old_radius, -12.0, 12.0)
            corrected[:, j] .+= delta .* direction
        end
    end
    return corrected
end

function run()
    labels, E, V, n = load_data()
    center = vec(mean(E; dims=2))
    @printf("Loaded %d channels; sampled %d/%d vertices.\n", length(labels), size(V, 2), n)
    println("Comparing affine baseline with local radial correction (no vertex correspondence).")
    output = joinpath(ROOT, "local_shape_adaptation_results.csv")
    open(output, "w") do io
        println(io, "scenario,label,affine_error_mm,local_error_mm,affine_snapped_error_mm,local_snapped_error_mm")
        for scenario in SCENARIOS
            # Exact deformation available to TEST HARNESS ONLY.
            target = deform(V, center, scenario)
            truth = deform(E, center, scenario)
            ms, mt, scale = axis_fit(V, target)
            affine_head = axis_transform(V, ms, mt, scale)
            affine_elec = axis_transform(E, ms, mt, scale)
            local_elec = local_radial_correct(affine_elec, affine_head, target, mt)
            tree = KDTree(target)
            err0 = Float64[]; err1 = Float64[]
            snap0 = Float64[]; snap1 = Float64[]
            for i in eachindex(labels)
                idx0, _ = nn(tree, affine_elec[:, i])
                idx1, _ = nn(tree, local_elec[:, i])
                a = norm(affine_elec[:, i] - truth[:, i])
                b = norm(local_elec[:, i] - truth[:, i])
                c = norm(target[:, idx0] - truth[:, i])
                d = norm(target[:, idx1] - truth[:, i])
                push!(err0, a); push!(err1, b)
                push!(snap0, c); push!(snap1, d)
                @printf(io, "%s,%s,%.6f,%.6f,%.6f,%.6f\n", scenario, labels[i], a, b, c, d)
            end
            @printf("%-19s  mapping median/max: affine %5.2f/%5.2f  local %5.2f/%5.2f mm\n",
                    scenario, median(err0), maximum(err0), median(err1), maximum(err1))
            @printf("                     final median: affine %.2f  local %.2f mm\n",
                    median(snap0), median(snap1))
        end
    end
    println("\nSaved: $output")
    println("Local radial registration is an EXPERIMENT, not guaranteed to beat affine.")
    println("Surface shape alone cannot uniquely determine tangential electrode movement.")
end
end
LocalShapeAdaptation.run()
