"""
Julia-only, conservative scalp-cap registration of a sculpted human-head STL
against the fsaverage outer-skin OBJ.

Requires saved manual initial alignment: registration_alignment.toml
Inputs: bem/scalp_mesh.obj, head_model/realistic_head.stl,
        bem/electrodes_mapped.csv
Output: registration_scalp_refined.toml (UNVALIDATED)

Unlike all-head ICP, optimizes an *upper scalp cap*, holds transformation
near manual initial alignment, and uses symmetric robust nearest-neighbor error.
No EEG electrodes are permanently moved or marked as validated by this script.
"""

using GLMakie
using FileIO
using MeshIO
using GeometryBasics
using DelimitedFiles
using NearestNeighbors
using LinearAlgebra
using Statistics
using TOML
using Printf

GLMakie.activate!(inline=false)

# --- Helpers ----------------------------------------------------------
function vertex_matrix(mesh)
    pts = GeometryBasics.coordinates(mesh)
    xyz = Matrix{Float64}(undef, 3, length(pts))
    for (i, p) in enumerate(pts)
        xyz[:, i] .= (p[1], p[2], p[3])
    end
    return xyz
end

function transform_points(A, P)
    return A[1:3, 1:3] * P .+ A[1:3, 4]
end

# Deterministic voxel grid: reduces triangle-density bias in sculpted STL.
function voxel_sample(P; spacing=3.0, limit=1800)
    keep = Int[]
    seen = Set{NTuple{3, Int}}()
    for i in axes(P, 2)
        key = ntuple(k -> floor(Int, P[k, i] / spacing), 3)
        if !(key in seen)
            push!(seen, key)
            push!(keep, i)
        end
    end
    stride = max(1, cld(length(keep), limit))
    return P[:, keep[1:stride:end]]
end

function nearest_distances(tree, P)
    d = Vector{Float64}(undef, size(P, 2))
    for i in axes(P, 2)
        _, distances = knn(tree, view(P, :, i), 1, true)
        d[i] = distances[1]
    end
    return d
end

function trimmed_mean(d; fraction=0.75)
    k = max(1, floor(Int, fraction * length(d)))
    return mean(sort(d)[1:k])
end

function incremental_rotation(a)  # X/Y/Z small adjustments, degrees
    x, y, z = deg2rad.(a)
    Rx = [1.0 0.0 0.0; 0.0 cos(x) -sin(x); 0.0 sin(x) cos(x)]
    Ry = [cos(y) 0.0 sin(y); 0.0 1.0 0.0; -sin(y) 0.0 cos(y)]
    Rz = [cos(z) -sin(z) 0.0; sin(z) cos(z) 0.0; 0.0 0.0 1.0]
    return Rz * Ry * Rx
end

# p_world_new = pivot + shift + scale_delta*R_delta*(p_world_old-pivot)
function adjusted_affine(A0, pivot, params)
    R = incremental_rotation(params[1:3])
    d = params[4:6]
    s = 1.0 + params[7]
    A = Matrix{Float64}(I, 4, 4)
    A[1:3, 1:3] .= (s .* R) * A0[1:3, 1:3]
    A[1:3, 4] .= pivot .+ d .+ (s .* R) * (A0[1:3, 4] .- pivot)
    return A
end

function run_registration()
    root = @__DIR__
    ref_file = joinpath(root, "bem", "scalp_mesh.obj")
    sculpt_file = joinpath(root, "head_model", "realistic_head.stl")
    csv_file = joinpath(root, "bem", "electrodes_mapped.csv")
    manual_file = joinpath(root, "registration_alignment.toml")
    for f in (ref_file, sculpt_file, csv_file, manual_file)
        isfile(f) || error("Missing input: $f")
    end

    ref_mesh = FileIO.load(ref_file)
    sculpt_mesh = FileIO.load(sculpt_file)
    ref = vertex_matrix(ref_mesh)
    sculpt = vertex_matrix(sculpt_mesh)

    saved = TOML.parsefile(manual_file)
    rows = saved["affine_4x4_rows"]
    length(rows) == 4 && all(length(row) == 4 for row in rows) ||
        error("Expected a 4x4 affine_4x4_rows in registration_alignment.toml")
    A0 = [Float64(rows[i][j]) for i in 1:4, j in 1:4]
    isapprox(A0[4, :], [0.0, 0.0, 0.0, 1.0]; atol=1e-6) || error("Unexpected affine last row")
    det(A0[1:3, 1:3]) > 0 || error("Initial transform appears reflected")

    # ONE anatomical region in ONE coordinate system (fsaverage MRI mm).
    # Exclude the lower face, ears and neck while fitting the scalp cap.
    zmin, zmax = extrema(ref[3, :])
    zcut = zmax - 0.38 * (zmax - zmin)
    ref_cap = ref[:, findall(ref[3, :] .>= zcut)]
    ref_sample = voxel_sample(ref_cap; spacing=3.0, limit=2000)
    size(ref_sample, 2) > 150 || error("Too few reference scalp-cap points")
    reference_tree = KDTree(ref_sample)

    # Pre-sample the sculpt before repeated transformations for speed.
    step = max(1, cld(size(sculpt, 2), 250_000))
    raw_sparse = sculpt[:, 1:step:end]
    initial_aligned = transform_points(A0, raw_sparse)
    ids = findall(initial_aligned[3, :] .>= zcut - 15.0)
    length(ids) > 150 || error("No sculpt scalp cap: check initial orientation")
    sculpt_cap = voxel_sample(initial_aligned[:, ids]; spacing=3.0, limit=1600)

    # These sample coordinates are already in fsaverage space under A0.
    # Incremental candidate parameters therefore transform them directly.
    pivot = vec(mean(ref_sample, dims=2))

    function aligned_cap(params)
        R = incremental_rotation(params[1:3])
        s = 1 + params[7]
        return pivot .+ params[4:6] .+ (s .* R) * (sculpt_cap .- pivot)
    end

    function score(params; diagnostics=false)
        P0 = aligned_cap(params)
        P = P0[:, findall(P0[3, :] .>= zcut)]
        if size(P, 2) < 100
            return diagnostics ? (Inf, Inf, Inf) : Inf
        end
        df = nearest_distances(reference_tree, P)
        dr = nearest_distances(KDTree(P), ref_sample)
        # Symmetric trimmed distance penalizes both missing and extraneous cap.
        geometric = (trimmed_mean(df) + trimmed_mean(dr)) / 2
        # Mild anchoring discourages drift away from known manual orientation.
        regularizer = 0.25 * norm(params[1:3]) +
                      0.08 * norm(params[4:6]) + 20.0 * abs(params[7])
        if diagnostics
            return geometric, median(df), quantile(df, 0.90)
        end
        return geometric + regularizer
    end

    params = zeros(7) # 3 rotations, 3 translations, proportional scale adjustment
    before = score(params; diagnostics=true)
    @printf("Initial upper-cap gap (symmetric trimmed): %.2f mm\n", before[1])
    @printf("Fitting only vertices with MRI Z >= %.1f mm\n", zcut)

    # Conservative coordinate search (NO large unrestricted ICP changes).
    # Rotation <= 5 degrees, translation <= 12 mm, scale <= 2%.
    limits = [5.0, 5.0, 5.0, 12.0, 12.0, 12.0, 0.02]
    best_score = score(params)
    for (rot_step, shift_step, scale_step) in ((2.0, 4.0, 0.01),
                                              (1.0, 2.0, 0.005),
                                              (0.5, 1.0, 0.0025))
        step_sizes = [fill(rot_step, 3); fill(shift_step, 3); scale_step]
        for pass in 1:3
            improved = false
            for axis in eachindex(params), direction in (-1.0, 1.0)
                candidate = copy(params)
                candidate[axis] += direction * step_sizes[axis]
                abs(candidate[axis]) <= limits[axis] || continue
                candidate_score = score(candidate)
                if candidate_score < best_score - 1e-5
                    params = candidate
                    best_score = candidate_score
                    improved = true
                end
            end
            !improved && break
        end
    end

    after = score(params; diagnostics=true)
    refined_A = adjusted_affine(A0, pivot, params)
    @printf("Final upper-cap gap (symmetric trimmed): %.2f mm\n", after[1])
    @printf("Rot adjustments (degrees): %s\n", string(round.(params[1:3]; digits=2)))
    @printf("Translation adjustments (mm): %s\n", string(round.(params[4:6]; digits=2)))
    @printf("Relative scale adjustment: %.3f%%\n", 100 * params[7])
    @printf("Source-to-reference median / P90 in cap: %.2f / %.2f mm\n", after[2], after[3])

    out_path = joinpath(root, "registration_scalp_refined.toml")
    open(out_path, "w") do io
        TOML.print(io, Dict(
            "status" => "SCALP_CAP_GEOMETRIC_FIT_UNVALIDATED",
            "source" => "head_model/realistic_head.stl",
            "target" => "bem/scalp_mesh.obj",
            "upper_cap_z_cut_mm" => zcut,
            "initial_sym_trimmed_gap_mm" => before[1],
            "final_sym_trimmed_gap_mm" => after[1],
            "rotation_adjustment_deg" => params[1:3],
            "translation_adjustment_mm" => params[4:6],
            "relative_scale_adjustment" => params[7],
            "affine_4x4_rows" => [collect(refined_A[i, :]) for i in 1:4]
        ))
    end
    println("Saved provisional alignment: $out_path")

    # Draw comparison. Original electrodes stay fixed on the reference model.
    sculpt_aligned = transform_points(refined_A, sculpt)
    aligned_mesh = GeometryBasics.Mesh(
        [Point3f(sculpt_aligned[:, i]...) for i in axes(sculpt_aligned, 2)],
        GeometryBasics.faces(sculpt_mesh)
    )
    electrode_data, _ = readdlm(csv_file, ',', Any, '\n'; header=true)
    labels = string.(electrode_data[:, 1])
    elec = permutedims(Float32.(electrode_data[:, 2:4]))

    # Diagnostics ONLY; don't automatically move electrodes to another model yet.
    # Keep lower scalp electrodes in the candidate set, but exclude neck/bust.
    candidate_ids = findall(sculpt_aligned[3, :] .>= minimum(elec[3, :]) - 10)
    if length(candidate_ids) >= 100
        electrode_gaps = nearest_distances(KDTree(sculpt_aligned[:, candidate_ids]), elec)
        @printf("Electrode-to-sculpt nearest-vertex gaps: median %.2f mm, max %.2f mm\n",
                median(electrode_gaps), maximum(electrode_gaps))
        for i in sortperm(electrode_gaps; rev=true)[1:min(5, length(electrode_gaps))]
            @printf("  %-5s  gap %.2f mm\n", labels[i], electrode_gaps[i])
        end
        maximum(electrode_gaps) > 12 && @warn "Electrode offset >12 mm: registration still needs checking"
    end

    fig = Figure(size=(1100, 850))
    ax = Axis3(fig[1, 1], title="Constrained upper-scalp registration (UNVALIDATED)",
               aspect=:data, viewmode=:fit, azimuth=pi/2, elevation=0.2)
    mesh!(ax, ref_mesh; color=RGBAf(0.0, 0.75, 0.95, 0.2), transparency=true)
    mesh!(ax, aligned_mesh; color=RGBAf(0.75, 0.77, 0.81, 0.88), transparency=true)
    scatter!(ax, elec[1, :], elec[2, :], elec[3, :];
             color=:orange, markersize=9)
    hidedecorations!(ax)
    hidespines!(ax)

    controls = fig[2, 1] = GridLayout()
    for (j, (name, az, el)) in enumerate([
        ("Front", pi/2, 0.15), ("Side", 0.0, 0.15),
        ("Back", -pi/2, 0.15), ("Top", pi/2, pi/2 - 0.01)
    ])
        button = controls[1, j] = Button(fig, label=name)
        on(button.clicks) do _
            ax.azimuth[] = az
            ax.elevation[] = el
        end
    end
    Label(fig[3, 1], @sprintf("Scalp-cap symmetric trimmed gap: %.1f -> %.1f mm | Unvalidated",
                             before[1], after[1]), fontsize=15)
    display(GLMakie.Screen(), fig)
    return refined_A
end

run_registration()
