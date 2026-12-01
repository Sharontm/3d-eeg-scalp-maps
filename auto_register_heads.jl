using GLMakie
using FileIO
using MeshIO
using GeometryBasics
using DelimitedFiles
using NearestNeighbors
using LinearAlgebra
using Statistics
using Printf
using TOML

GLMakie.activate!(inline=false)

root = @__DIR__
ref_path = joinpath(root, "bem", "scalp_mesh.obj")
sculpt_path = joinpath(root, "head_model", "realistic_head.stl")
csv_path = joinpath(root, "bem", "electrodes_mapped.csv")
manual_path = joinpath(root, "registration_alignment.toml")

for file in (ref_path, sculpt_path, csv_path, manual_path)
    isfile(file) || error("Missing $file. Save the manual preview alignment first.")
end

# --------------------------------------------------------------------
# 1. Read the existing geometry and saved preliminary alignment
# --------------------------------------------------------------------
ref_mesh = FileIO.load(ref_path)
sculpt_mesh = FileIO.load(sculpt_path)

# Put one mesh vertex in each COLUMN of a 3 x N matrix.
function vertex_matrix(mesh)
    pts = GeometryBasics.coordinates(mesh)
    xyz = Matrix{Float64}(undef, 3, length(pts))
    for (i, p) in enumerate(pts)
        xyz[1,i] = p[1]
        xyz[2,i] = p[2]
        xyz[3,i] = p[3]
    end
    return xyz
end

ref = vertex_matrix(ref_mesh)
sculpt = vertex_matrix(sculpt_mesh)

manual = TOML.parsefile(manual_path)
haskey(manual, "affine_4x4_rows") ||
    error("The saved TOML is missing affine_4x4_rows. Re-save from preview_alignment_v2.jl")
rows = manual["affine_4x4_rows"]
(length(rows) == 4 && all(length(row) == 4 for row in rows)) ||
    error("Expected four rows of four numbers in affine_4x4_rows")
A0 = Matrix{Float64}(undef, 4, 4)
for i in 1:4, j in 1:4
    A0[i,j] = Float64(rows[i][j])
end
A = copy(A0)  # The STL -> fsaverage / MRI transform in millimeters.

function transform_vertices(A, xyz)
    return A[1:3, 1:3] * xyz .+ reshape(A[1:3, 4], 3, 1)
end

# --------------------------------------------------------------------
# 2. Focus alignment on the upper head, not the lower face or shoulders
# --------------------------------------------------------------------
# These fractions are deliberately conservative and may need adjustment
# for a different STL. Do not refine an inverted/head-down initialization.
function upper_head_vertices(xyz; fraction=0.53, max_points=2000)
    zmax = maximum(xyz[3,:]); zmin = minimum(xyz[3,:])
    cutoff = zmax - fraction * (zmax - zmin)
    ids = findall(xyz[3,:] .>= cutoff)
    length(ids) >= 100 || error("Not enough upper-head vertices: check model orientation")
    stride = max(1, cld(length(ids), max_points))
    return xyz[:, ids[1:stride:end]]
end

ref_upper = upper_head_vertices(ref; fraction=0.55, max_points=10000)
sculpt_upper = upper_head_vertices(sculpt; fraction=0.53, max_points=1500)
ref_tree = KDTree(ref_upper)

function nearest_matches(tree, targets, points)
    ids = Vector{Int}(undef, size(points, 2))
    ds = Vector{Float64}(undef, size(points, 2))
    for i in axes(points, 2)
        nn, dd = knn(tree, view(points, :, i), 1, true)
        ids[i] = nn[1]
        ds[i] = dd[1]
    end
    return targets[:, ids], ds
end

# --------------------------------------------------------------------
# 3. Estimate a SIMILARITY update from matched point pairs (Kabsch SVD)
# --------------------------------------------------------------------
function fit_similarity(P, Q; allow_scale=true)
    size(P) == size(Q) || error("Point correspondence shape mismatch")
    pmean = mean(P, dims=2)
    qmean = mean(Q, dims=2)
    Pc = P .- pmean
    Qc = Q .- qmean
    decomp = svd(Pc * Qc')
    V = decomp.Vt'
    correction = Diagonal([1.0, 1.0, det(V * decomp.U') < 0 ? -1.0 : 1.0])
    R = V * correction * decomp.U'  # Proper rotation, no mirror/reflection.
    delta_scale = if allow_scale
        numerator = sum((R * Pc) .* Qc)
        denominator = sum(abs2, Pc)
        denominator > 1e-12 ? numerator / denominator : 1.0
    else
        1.0
    end
    # Limit the size of each update; avoids sudden scale changes.
    delta_scale = clamp(delta_scale, 0.99, 1.01)
    t = vec(qmean .- delta_scale .* R * pmean)
    return delta_scale, R, t
end

function metric(A)
    P = transform_vertices(A, sculpt_upper)
    _, d = nearest_matches(ref_tree, ref_upper, P)
    return median(d), quantile(d, 0.90)
end

initial_median, initial_p90 = metric(A)
@printf("Initial upper-head median gap: %.2f mm; 90th percentile: %.2f mm\n",
        initial_median, initial_p90)

# --------------------------------------------------------------------
# 4. Iteratively refine the manual alignment (trimmed point-to-point ICP)
# --------------------------------------------------------------------
MAX_ITER = 35
KEEP_FRACTION = 0.70  # Ignore 30% largest surface mismatches each round.
initial_scale = cbrt(abs(det(A0[1:3, 1:3])))
best_A = copy(A)
best_gap = initial_median

for iteration in 1:MAX_ITER
    global A, best_gap, best_A
    P = transform_vertices(A, sculpt_upper)
    Q, d = nearest_matches(ref_tree, ref_upper, P)
    nkeep = max(6, floor(Int, KEEP_FRACTION * length(d)))
    keep = sortperm(d)[1:nkeep]
    ds, Rdelta, tdelta = fit_similarity(P[:, keep], Q[:, keep])

    # Keep total scale within 10% of the manual scale.
    current_scale = cbrt(abs(det(A[1:3, 1:3])))
    target_scale = clamp(current_scale * ds, 0.90 * initial_scale, 1.10 * initial_scale)
    ds = target_scale / current_scale
    tdelta = vec(mean(Q[:, keep], dims=2) .-
                 ds .* Rdelta * mean(P[:, keep], dims=2))

    update = Matrix{Float64}(I, 4, 4)
    update[1:3, 1:3] .= ds .* Rdelta
    update[1:3, 4] .= tdelta
    A = update * A

    gap, _ = metric(A)
    if gap < best_gap
        best_gap = gap
        best_A = copy(A)
    end
    if iteration == 1 || iteration % 5 == 0 || iteration == MAX_ITER
        @printf("ICP iteration %2d: median gap %.2f mm\n", iteration, gap)
    end
end

A = best_A
final_median, final_p90 = metric(A)
@printf("Final upper-head median gap: %.2f mm; 90th percentile: %.2f mm\n",
        final_median, final_p90)

# --------------------------------------------------------------------
# 5. Save the exact affine transform (STL -> fsaverage MRI coordinates)
# --------------------------------------------------------------------
trans_path = joinpath(root, "registration_icp.toml")
open(trans_path, "w") do io
    TOML.print(io, Dict(
        "status" => "AUTOMATIC_GEOMETRIC_FIT_NOT_ANATOMICAL_VALIDATION",
        "source" => "head_model/realistic_head.stl",
        "target" => "bem/scalp_mesh.obj",
        "units" => "millimeters in fsaverage MRI space",
        "method" => "trimmed point-to-point ICP initialized from manual alignment",
        "initial_median_gap_mm" => initial_median,
        "final_median_gap_mm" => final_median,
        "final_p90_gap_mm" => final_p90,
        "affine_4x4_rows" => [collect(A[i,:]) for i in 1:4]
    ))
end
println("Saved: $trans_path")

# --------------------------------------------------------------------
# 6. Preview electrode projection onto the ALIGNED realistic upper scalp
# --------------------------------------------------------------------
electrode_data, _ = readdlm(csv_path, ',', Any, '\n'; header=true)
labels = string.(electrode_data[:,1])
voltage = Float64.(electrode_data[:,5])
ref_electrodes = permutedims(Float64.(electrode_data[:,2:4]))  # 3 x 28

aligned_sculpt = transform_vertices(A, sculpt)

# Allow scalp vertices down to just below the lowest reference electrode.
# Prevent selecting very low neck / shoulder points.
cutoff = minimum(ref_electrodes[3,:]) - 12.0
scalp_indices = findall(aligned_sculpt[3,:] .>= cutoff)
length(scalp_indices) >= 100 || error("No plausible scalp vertices to project onto")

real_scalp = aligned_sculpt[:, scalp_indices]
real_tree = KDTree(real_scalp)
projected = Matrix{Float64}(undef, 3, length(labels))
gaps = Float64[]

for i in eachindex(labels)
    idx, d = knn(real_tree, view(ref_electrodes,:,i), 1, true)
    projected[:,i] = real_scalp[:,idx[1]]
    push!(gaps, d[1])
end

@printf("Electrode-to-sculpt median gap: %.2f mm; maximum: %.2f mm\n",
        median(gaps), maximum(gaps))
if maximum(gaps) > 12.0
    @warn "At least one electrode is >12 mm from the sculpted surface. Check alignment and scalp regions."
end

# This CSV intentionally marks the mapping as a PREVIEW, not validated.
preview_csv = joinpath(root, "electrodes_on_sculpt_preview.csv")
open(preview_csv, "w") do io
    println(io,"label,x_mm,y_mm,z_mm,voltage_uv,reference_to_sculpt_gap_mm")
    for i in eachindex(labels)
        @printf(io, "%s,%.6f,%.6f,%.6f,%.6f,%.6f\n", labels[i],
                projected[1,i], projected[2,i], projected[3,i], voltage[i], gaps[i])
    end
end
println("Saved: $preview_csv")

# --------------------------------------------------------------------
# 7. Visual check: cyan fsaverage + grey aligned sculpt + projected markers
# --------------------------------------------------------------------
aligned_points = [Point3f(aligned_sculpt[:,i]...) for i in axes(aligned_sculpt,2)]
aligned_mesh = GeometryBasics.Mesh(aligned_points, GeometryBasics.faces(sculpt_mesh))

fig = Figure(size=(1180,840))
ax = Axis3(fig[1,1], title="Automatic ICP alignment (unvalidated)",
           aspect=:data, viewmode=:fit, azimuth=pi/2, elevation=0.2)
mesh!(ax, ref_mesh, color=RGBAf(0.0,0.75,0.9,0.22), transparency=true)
mesh!(ax, aligned_mesh, color=RGBAf(0.75,0.77,0.81,0.85), transparency=true)
scatter!(ax, projected[1,:], projected[2,:], projected[3,:];
         color=voltage, colormap=:viridis, colorrange=extrema(voltage),
         markersize=14, strokecolor=:black, strokewidth=0.7)
# Show where the original fsaverage markers were, for comparison.
scatter!(ax, ref_electrodes[1,:], ref_electrodes[2,:], ref_electrodes[3,:];
         color=:orange, markersize=5)
hidedecorations!(ax); hidespines!(ax)

controls = fig[2,1] = GridLayout()
for (j,(name,az,el)) in enumerate([
    ("Front",pi/2,0.15), ("Side",0.0,0.15),
    ("Back",-pi/2,0.15), ("Top",pi/2,pi/2-0.01)
])
    btn = controls[1,j] = Button(fig, label=name)
    on(btn.clicks) do _
        ax.azimuth[] = az
        ax.elevation[] = el
    end
end
Label(fig[3,1], @sprintf("Upper-scalp median gap: %.1f → %.1f mm | Electrodes: %.1f mm median, %.1f mm max | UNVALIDATED",
                         initial_median, final_median, median(gaps), maximum(gaps)), fontsize=15)
display(GLMakie.Screen(), fig)
