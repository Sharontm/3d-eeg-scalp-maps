module NonrigidSurfaceMapping
using FileIO, MeshIO, GeometryBasics, LinearAlgebra, Statistics
using DelimitedFiles, NearestNeighbors, TOML, Printf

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
    R = A[1:3, 1:3]; t = A[1:3, 4]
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

# Oracle deformation: available ONLY to the synthetic test harness.
function deform(P, center, scenario)
    X = P .- reshape(center, 3, 1)
    if scenario == "larger_10pct"
        return reshape(center, 3, 1) .+ 1.10 .* X
    elseif scenario == "wider_15pct"
        return reshape(center, 3, 1) .+ reshape([1.15, 1., 1.], 3, 1) .* X
    elseif scenario == "longer_12pct"
        return reshape(center, 3, 1) .+ reshape([1., 1.12, 1.], 3, 1) .* X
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

# Smoothed displacement from a sparse set of moving anchors.
# Shepard/Gaussian kernel, limited to nearby anchors; no mesh vertex IDs are paired.
function smooth_displacement(points, anchors, residuals, tree; bandwidth=34., neighbors=60)
    disp = zeros(Float64, 3, size(points, 2))
    for j in axes(points, 2)
        inds, ds = knn(tree, points[:, j], min(neighbors, size(anchors, 2)), true)
        w = exp.(-0.5 .* (ds ./ bandwidth).^2)
        sw = sum(w)
        sw > 1e-12 || continue
        disp[:, j] = residuals[:, inds] * (w ./ sw)
    end
    return disp
end

# Estimate a regularized, incremental deformation from surface geometry.
# This cannot infer tangential correspondences unambiguously, so it may fail.
function estimate_nonrigid(base_head, target_head, initial_electrodes;
                           anchor_count=900, iterations=4, step=0.55)
    target_tree = KDTree(target_head)
    anchor_indices = round.(Int, range(1, size(base_head, 2); length=anchor_count))
    anchors0 = base_head[:, anchor_indices]
    moved = copy(anchors0)
    estimates = copy(initial_electrodes)

    for _ in 1:iterations
        residual = zeros(Float64, 3, size(moved, 2))
        for j in axes(moved, 2)
            idx, dist = nn(target_tree, moved[:, j])
            # Do not let distant or ambiguous matches dominate the warp.
            if dist < 14.0
                residual[:, j] = target_head[:, idx] - moved[:, j]
            end
        end
        # Smooth anchored displacement field; keep adjustments bounded.
        anchor_tree = KDTree(moved)
        anchor_move = smooth_displacement(moved, moved, residual, anchor_tree)
        electrode_move = smooth_displacement(estimates, moved, residual, anchor_tree)
        for mat in (anchor_move, electrode_move)
            for j in axes(mat, 2)
                r = norm(mat[:, j]); r > 6 && (mat[:, j] .*= 6 / r)
            end
        end
        moved .+= step .* anchor_move
        estimates .+= step .* electrode_move
    end
    return estimates
end

function run()
    labels, E, V, n = load_data()
    center = vec(mean(E; dims=2))
    @printf("Loaded %d channels; sampled %d/%d vertices.\n", length(labels), size(V, 2), n)
    println("Geometry-only test: affine baseline vs regularized non-rigid surface matching.")
    println("No oracle deformation parameters or vertex pairings enter estimation.")

    output = joinpath(ROOT, "nonrigid_surface_mapping_results.csv")
    open(output, "w") do io
        println(io, "scenario,label,affine_mapping_error_mm,nonrigid_mapping_error_mm,affine_snapped_error_mm,nonrigid_snapped_error_mm")
        for scenario in SCENARIOS
            # Known deformation used only by the benchmark generator and evaluator.
            target = deform(V, center, scenario)
            truth = deform(E, center, scenario)
            ms, mt, scales = axis_fit(V, target)
            fitted_head = axis_transform(V, ms, mt, scales)
            affine_elec = axis_transform(E, ms, mt, scales)
            nonrigid_elec = estimate_nonrigid(fitted_head, target, affine_elec)

            target_tree = KDTree(target)
            ea = Float64[]; en = Float64[]; sa = Float64[]; sn = Float64[]
            for i in eachindex(labels)
                ia, _ = nn(target_tree, affine_elec[:, i])
                inr, _ = nn(target_tree, nonrigid_elec[:, i])
                a = norm(affine_elec[:, i] - truth[:, i])
                b = norm(nonrigid_elec[:, i] - truth[:, i])
                c = norm(target[:, ia] - truth[:, i])
                d = norm(target[:, inr] - truth[:, i])
                push!(ea, a); push!(en, b); push!(sa, c); push!(sn, d)
                @printf(io, "%s,%s,%.6f,%.6f,%.6f,%.6f\n", scenario, labels[i], a, b, c, d)
            end
            @printf("%-19s  mapping median/max: affine %.2f/%.2f  nonrigid %.2f/%.2f mm\n",
                    scenario, median(ea), maximum(ea), median(en), maximum(en))
            @printf("                     snapped median: affine %.2f  nonrigid %.2f mm\n",
                    median(sa), median(sn))
        end
    end
    println("\nSaved: $output")
    println("This experiment does NOT certify anatomical electrode placement.")
    println("If nonrigid underperforms, the next stage is anatomy/landmark-constrained mapping.")
end
end

NonrigidSurfaceMapping.run()
