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
root = @__DIR__
reg_path = joinpath(root, "registration_scalp_refined.toml")
stl_path = joinpath(root, "head_model", "realistic_head.stl")
ref_path = joinpath(root, "bem", "scalp_mesh.obj")
csv_path = joinpath(root, "bem", "electrodes_mapped.csv")
for path in (reg_path, stl_path, ref_path, csv_path)
    isfile(path) || error("Missing input: $path")
end

function xyz_matrix(mesh)
    pts = GeometryBasics.coordinates(mesh)
    X = Matrix{Float64}(undef, 3, length(pts))
    for (i, p) in enumerate(pts)
        X[:, i] .= (p[1], p[2], p[3])
    end
    return X
end

# This affine maps ORIGINAL STL coordinates into fsaverage MRI coordinates (mm).
reg = TOML.parsefile(reg_path)
rows = reg["affine_4x4_rows"]
length(rows) == 4 && all(length(r) == 4 for r in rows) ||
    error("Expected four rows of four numbers in registration file")
A = [Float64(rows[i][j]) for i in 1:4, j in 1:4]
isapprox(A[4, :], [0, 0, 0, 1]; atol=1e-6) ||
    error("Invalid affine last row")

sculpt = FileIO.load(stl_path)
reference = FileIO.load(ref_path)
P = xyz_matrix(sculpt)
sculpt_in_mri = A[1:3, 1:3] * P .+ reshape(A[1:3, 4], 3, 1)

raw, _ = readdlm(csv_path, ',', Any, '\n'; header=true)
labels = string.(raw[:, 1])
E = permutedims(Float64.(raw[:, 2:4]))
voltage = Float64.(raw[:, 5])
length(labels) == 28 || @warn "Expected 28 electrodes, got $(length(labels))"

# Restrict the nearest-neighbor search to the scalp level rather than neck/bust.
# This is a *candidate* projection only; forehead/ear exclusions need validation.
low_z = minimum(E[3, :]) - 10.0
ids = findall(sculpt_in_mri[3, :] .>= low_z)
length(ids) > 100 || error("Too few vertices above EEG scalp height")
step = max(1, cld(length(ids), 120_000))
ids = ids[1:step:end]
scalp_candidates = sculpt_in_mri[:, ids]
tree = KDTree(scalp_candidates)

projected = similar(E)
gaps = zeros(Float64, size(E, 2))
for i in axes(E, 2)
    ind, dist = knn(tree, E[:, i], 1, true)
    projected[:, i] = scalp_candidates[:, ind[1]]
    gaps[i] = dist[1]
end

# Lift projected markers ONLY for visibility; distance calculations use true mesh points.
head_center = vec(mean(scalp_candidates; dims=2))
visible = copy(projected)
for i in axes(visible, 2)
    direction = projected[:, i] - head_center
    visible[:, i] .+= 1.5 .* direction ./ max(norm(direction), 1e-9)
end

println("\n=== CANDIDATE PROJECTION CHECK (NOT VALIDATED) ===")
@printf("Median nearest-vertex gap: %.2f mm\n", median(gaps))
@printf("Maximum nearest-vertex gap: %.2f mm\n", maximum(gaps))
for i in sortperm(gaps; rev=true)
    @printf("%-6s  %6.2f mm\n", labels[i], gaps[i])
end
println("Note: input fsaverage markers were previously lifted ~2 mm for display.")

# Write diagnostic output under a NEW filename, not the established mapped CSV.
out = joinpath(root, "electrodes_on_sculpt_CANDIDATES.csv")
open(out, "w") do io
    println(io, "label,x_mm,y_mm,z_mm,voltage_uv,nearest_vertex_gap_mm,status")
    for i in eachindex(labels)
        @printf(io, "%s,%.6f,%.6f,%.6f,%.6f,%.6f,UNVALIDATED\n",
                labels[i], projected[1, i], projected[2, i], projected[3, i],
                voltage[i], gaps[i])
    end
end
println("Saved diagnostic candidates: $out")

aligned_mesh = GeometryBasics.Mesh(
    [Point3f(sculpt_in_mri[:, i]...) for i in axes(sculpt_in_mri, 2)],
    GeometryBasics.faces(sculpt)
)
fig = Figure(size=(1180, 850))
ax = Axis3(fig[1, 1]; title="Candidate EEG positions on sculpted head — NOT VALIDATED",
           aspect=:data, viewmode=:fit, azimuth=pi/2, elevation=0.2)
mesh!(ax, aligned_mesh; color=RGBf(0.77, 0.79, 0.83), shading=true)
ref_plot = mesh!(ax, reference; color=RGBAf(0.0, 0.73, 0.95, 0.20),
                 transparency=true, visible=false)
original_plot = scatter!(ax, E[1, :], E[2, :], E[3, :];
                         markersize=10, color=:orange, visible=false)

# Blue: candidates within an illustrative 8 mm of the reference marker;
# red: candidates with a larger mismatch. 8 mm is NOT a clinical threshold.
good = findall(d -> d <= 8, gaps)
bad = findall(d -> d > 8, gaps)
if !isempty(good)
    scatter!(ax, visible[1, good], visible[2, good], visible[3, good];
             color=:deepskyblue, markersize=16, strokecolor=:black, strokewidth=0.5)
end
if !isempty(bad)
    scatter!(ax, visible[1, bad], visible[2, bad], visible[3, bad];
             color=:red, markersize=18, strokecolor=:black, strokewidth=0.5)
end

important = Set(["FP1", "FP2", "FZ", "CZ", "PZ", "C3", "C4", "O1", "O2"])
for i in eachindex(labels)
    if uppercase(labels[i]) in important || i in bad
        text!(ax, [Point3f(visible[:, i]...)]; text=[labels[i]],
              color=:black, fontsize=13, align=(:center, :bottom))
    end
end
hidedecorations!(ax)
hidespines!(ax)

controls = fig[2, 1] = GridLayout()
for (j, (name, az, el)) in enumerate([
    ("Front", pi/2, 0.15), ("Side", 0.0, 0.15),
    ("Back", -pi/2, 0.15), ("Top", pi/2, pi/2-0.01)
])
    b = controls[1, j] = Button(fig, label=name)
    on(b.clicks) do _
        ax.azimuth[] = az
        ax.elevation[] = el
    end
end
show_ref = controls[1, 5] = Button(fig, label="Toggle fsaverage + original")
on(show_ref.clicks) do _
    ref_plot.visible[] = !ref_plot.visible[]
    original_plot.visible[] = ref_plot.visible[]
end
Label(fig[3, 1], "Blue = candidate ≤8 mm | Red = candidate >8 mm | Original fsaverage markers = orange (toggle)", fontsize=14)
display(GLMakie.Screen(), fig)
