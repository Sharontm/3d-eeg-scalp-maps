module BlindHeadshapeMapping

using FileIO, MeshIO, GeometryBasics
using DelimitedFiles, LinearAlgebra, Statistics, NearestNeighbors, TOML, Printf

const ROOT = @__DIR__
const SCENARIOS = ("larger_10pct", "wider_15pct", "longer_12pct", "smooth_asymmetry")

function load_data()
    csv_path = joinpath(ROOT, "electrodes_on_sculpt_CANDIDATES.csv")
    reg_path = joinpath(ROOT, "registration_scalp_refined.toml")
    stl_path = joinpath(ROOT, "head_model", "realistic_head.stl")
    for path in (csv_path, reg_path, stl_path)
        isfile(path) || error("Missing input file: $path")
    end
    rows, _ = readdlm(csv_path, ',', Any, '\n'; header=true)
    labels = strip.(string.(rows[:, 1]))
    E = permutedims(Float64.(rows[:, 2:4])) # 3 x 28
    size(E, 2) == 28 || @warn "Expected 28 channels, got $(size(E, 2))"

    affrows = TOML.parsefile(reg_path)["affine_4x4_rows"]
    A = [Float64(affrows[i][j]) for i in 1:4, j in 1:4]
    R = A[1:3, 1:3]
    t = A[1:3, 4]

    head = FileIO.load(stl_path)
    verts = GeometryBasics.coordinates(head)
    n = length(verts)
    stride = max(1, cld(n, 200_000))
    sampled_indices = 1:stride:n
    V = Matrix{Float64}(undef, 3, length(sampled_indices))
    for (j, i) in enumerate(sampled_indices)
        p = verts[i]
        V[:, j] = R * Float64[p[1], p[2], p[3]] + t
    end
    return labels, E, V, n
end

# TEST HARNESS ONLY. The estimator below is never given scenario or parameters.
function make_test_shape(P, center, scenario)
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
    error("Unknown test case $scenario")
end

# MAPPING ALGORITHM. Receives only reference/target point-cloud coordinates
# (without point correspondences), and returns an axis-wise affine map.
# Since both shapes already share orientation, per-axis mean and standard
# deviation are sufficient for recovering axis-wise scaling and translation.
function estimate_axis_affine(source::AbstractMatrix, target::AbstractMatrix)
    size(source, 1) == 3 && size(target, 1) == 3 ||
        error("Point clouds must have shape 3 x N")
    mu_s = vec(mean(source; dims=2))
    mu_t = vec(mean(target; dims=2))
    sd_s = vec(std(source; dims=2, corrected=false))
    sd_t = vec(std(target; dims=2, corrected=false))
    minimum(sd_s) > 1e-8 || error("Degenerate source head geometry")
    scale = sd_t ./ sd_s
    return mu_s, mu_t, scale
end

apply_axis_affine(P, mu_s, mu_t, scale) =
    reshape(mu_t, 3, 1) .+
    reshape(scale, 3, 1) .* (P .- reshape(mu_s, 3, 1))

function run()
    labels, E, V, total = load_data()
    center = vec(mean(E; dims=2))
    @printf("Loaded %d electrodes and sampled %d/%d head vertices.\n",
            size(E, 2), size(V, 2), total)
    println("Inference: per-axis shape statistics only; NO oracle parameters and NO vertex pairings.")
    println("Prerequisite: both heads share X/Y/Z anatomical orientation.\n")

    outfile = joinpath(ROOT, "blind_headshape_mapping_results.csv")
    open(outfile, "w") do io
        println(io, "scenario,label,true_x_mm,true_y_mm,true_z_mm," *
                    "predicted_x_mm,predicted_y_mm,predicted_z_mm," *
                    "snapped_x_mm,snapped_y_mm,snapped_z_mm," *
                    "mapping_error_mm,snap_distance_mm,final_error_mm")
        for scenario in SCENARIOS
            # The harness creates a synthetic target head and withheld truth.
            target_head = make_test_shape(V, center, scenario)
            truth = make_test_shape(E, center, scenario)

            # The estimator sees only two UNPAIRED shape point clouds.
            mu_s, mu_t, scale = estimate_axis_affine(V, target_head)
            estimated = apply_axis_affine(E, mu_s, mu_t, scale)

            # Snap to nearest sampled vertex (geometry approximation).
            tree = KDTree(target_head)
            map_err = Float64[]
            snap_dist = Float64[]
            final_err = Float64[]
            for i in eachindex(labels)
                idx, distance = nn(tree, estimated[:, i])
                snapped = target_head[:, idx]
                em = norm(estimated[:, i] - truth[:, i])
                ef = norm(snapped - truth[:, i])
                push!(map_err, em)
                push!(snap_dist, distance)
                push!(final_err, ef)
                @printf(io, "%s,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                    scenario, labels[i],
                    truth[:, i]...,
                    estimated[:, i]...,
                    snapped...,
                    em, distance, ef)
            end
            @printf("%-19s  mapping median/max: %6.3f / %6.3f mm | final median/max: %6.3f / %6.3f mm\n",
                scenario, median(map_err), maximum(map_err),
                median(final_err), maximum(final_err))
            @printf("                     inferred axis scales: X %.4f, Y %.4f, Z %.4f\n",
                scale...)
        end
    end
    println("\nSaved: $outfile")
    println("Mapping error = inferred coordinate vs held-out known position.")
    println("Final error = nearest sampled vertex vs held-out known position.")
    println("This tests axis-aligned synthetic variations, NOT anatomical correctness on novel human heads.")
end

end # module

BlindHeadshapeMapping.run()
