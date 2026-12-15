module HeadShapeBenchmark

using FileIO
using MeshIO
using GeometryBasics
using DelimitedFiles
using LinearAlgebra
using NearestNeighbors
using Statistics
using Printf
using TOML

const ROOT = @__DIR__

function read_points()
    path = joinpath(ROOT, "electrodes_on_sculpt_CANDIDATES.csv")
    isfile(path) || error("Missing file: $path")
    rows, _ = readdlm(path, ',', Any, '\n'; header=true)
    labels = strip.(string.(rows[:, 1]))
    P = permutedims(Float64.(rows[:, 2:4])) # 3 x electrode count
    size(P, 2) > 0 || error("No electrodes found")
    return labels, P
end

function read_affine()
    path = joinpath(ROOT, "registration_scalp_refined.toml")
    isfile(path) || error("Missing file: $path")
    rows = TOML.parsefile(path)["affine_4x4_rows"]
    A = [Float64(rows[i][j]) for i in 1:4, j in 1:4]
    return A
end

# A deterministic, smooth non-rigid warp that is not simply uniform scale.
# Coordinates are MRI-aligned millimeters; center removes dependence on origin.
function deform(P::AbstractMatrix, center::AbstractVector, scenario::String)
    Q = copy(P)
    X = P .- reshape(center, 3, 1)
    if scenario == "larger_10pct"
        Q .= reshape(center, 3, 1) .+ 1.10 .* X
    elseif scenario == "wider_15pct"
        Q .= reshape(center, 3, 1) .+ reshape([1.15, 1.00, 1.00], 3, 1) .* X
    elseif scenario == "longer_12pct"
        Q .= reshape(center, 3, 1) .+ reshape([1.00, 1.12, 1.00], 3, 1) .* X
    elseif scenario == "smooth_asymmetry"
        Q .= P
        # Localized right-vs-left and superior deformation, in mm.
        for i in axes(P, 2)
            x, y, z = X[:, i]
            # Primarily upper-head warping; smooth everywhere.
            cap = 1 / (1 + exp(-clamp(z / 15, -30, 30)))
            Q[1, i] += 7 * cap * tanh(y / 65)
            Q[2, i] += 5 * cap * tanh(x / 65)
            Q[3, i] += 3 * cap * (x / 90)^2
        end
    else
        error("Unknown scenario: $scenario")
    end
    return Q
end

function run()
    labels, E = read_points()
    affine = read_affine()
    mesh_path = joinpath(ROOT, "head_model", "realistic_head.stl")
    isfile(mesh_path) || error("Missing file: $mesh_path")
    head = FileIO.load(mesh_path)
    verts = GeometryBasics.coordinates(head)
    n = length(verts)
    # Sample mesh in ORIGINAL vertex order, as our previous diagnostic did.
    max_vertices = 200_000
    step = max(1, cld(n, max_vertices))
    selected = 1:step:n
    V = Matrix{Float64}(undef, 3, length(selected))
    R = affine[1:3, 1:3]
    t = affine[1:3, 4]
    for (j, i) in enumerate(selected)
        p = verts[i]
        V[:, j] = R * [Float64(p[1]), Float64(p[2]), Float64(p[3])] + t
    end
    # Center on the electrodes rather than the bust or STL origin.
    center = vec(mean(E; dims=2))
    @printf("Loaded %d channels and sampled %d/%d head vertices.\n",
            length(labels), size(V, 2), n)
    println("Synthetic shape changes use an EXACT KNOWN deformation (oracle),")
    println("followed by approximate nearest-vertex projection.")

    outfile = joinpath(ROOT, "headshape_benchmark.csv")
    scenarios = ["larger_10pct", "wider_15pct", "longer_12pct", "smooth_asymmetry"]
    open(outfile, "w") do io
        println(io, "scenario,label,true_x_mm,true_y_mm,true_z_mm,projected_x_mm,projected_y_mm,projected_z_mm,surface_snap_error_mm")
        for scenario in scenarios
            warped_vertices = deform(V, center, scenario)
            expected_electrodes = deform(E, center, scenario)
            tree = KDTree(warped_vertices)
            errs = Float64[]
            for i in axes(E, 2)
                idx, distance = nn(tree, expected_electrodes[:, i])
                estimated = warped_vertices[:, idx]
                push!(errs, distance)
                @printf(io, "%s,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                    scenario, labels[i], expected_electrodes[:, i]...,
                    estimated..., distance)
            end
            @printf("%-19s  median vertex snap = %.2f mm, max = %.2f mm\n",
                    scenario, median(errs), maximum(errs))
        end
    end
    println("Saved: ", outfile)
    println("NOTE: These are mesh sampling / snap errors, NOT automatic anatomical")
    println("electrode-placement errors. Next stage must infer mapping from the new mesh.")
end

end # module

HeadShapeBenchmark.run()
