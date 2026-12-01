
using MAT
using LinearAlgebra
using Downloads
using Printf
using Statistics

# ==========================================
# 1. FILE PATHS AND SETTINGS
# ==========================================

root = @__DIR__

erp_path = joinpath(
    root, "erp_data", "erpcore_10_P3.erp"
)

surf_path = joinpath(
    root, "bem", "outer_skin.surf"
)

trans_path = joinpath(
    root, "bem", "fsaverage-trans.fif"
)

montage_path = joinpath(
    root, "bem", "standard_1005.elc"
)

obj_path = joinpath(
    root, "bem", "scalp_mesh.obj"
)

csv_path = joinpath(
    root, "bem", "electrodes_mapped.csv"
)

time_ms = 300.0
condition = 1

montage_url = "https://raw.githubusercontent.com/mne-tools/mne-python/v1.6.1/mne/channels/data/montages/standard_1005.elc"

# ==========================================
# 2. BINARY DATA HELPERS
# ==========================================

# FreeSurfer and FIF use big-endian numbers.
read_be_int(io) =
    Int(reinterpret(Int32, ntoh(read(io, UInt32))))

read_be_float(io) =
    Float64(reinterpret(Float32, ntoh(read(io, UInt32))))

# ==========================================
# 3. READ FREESURFER SCALP MESH
# ==========================================

function read_freesurfer_surf(path)

    open(path, "r") do io

        magic = read(io, 3)

        magic == UInt8[0xff, 0xff, 0xfe] ||
            error("Invalid FreeSurfer surface format")

        readline(io)
        readline(io)

        nv = read_be_int(io)
        nf = read_be_int(io)

        vertices = Matrix{Float64}(undef, nv, 3)
        faces = Matrix{Int}(undef, nf, 3)

        for i in 1:nv, j in 1:3
            vertices[i, j] = read_be_float(io)
        end

        for i in 1:nf, j in 1:3
            faces[i, j] = read_be_int(io) + 1
        end

        return vertices, faces

    end

end

# ==========================================
# 4. READ FSAVERAGE COORDINATE TRANSFORM
# ==========================================

# Minimal FIF reader for the coordinate
# transformation tag in fsaverage-trans.fif.
# Not intended as a general FIF file reader.


function read_fsaverage_head_to_mri(path)

    bytes = read(path)
    n = length(bytes)

    n >= 120 || error("FIF file is unexpectedly small")

    # Look for the FIFF coordinate transformation tag.
    # Kind = 222, Type = 35, Size = 104 bytes.

    for offset in 0:(n - 120)

        io = IOBuffer(bytes)
        seek(io, offset)

        kind = read_be_int(io)

        # Skip bytes that are not a transformation tag
        kind == 222 || continue

        typ = read_be_int(io)
        sz = read_be_int(io)

        # Skip the next-tag pointer
        read_be_int(io)

        if typ != 35 || sz != 104
            continue
        end

        src = read_be_int(io)
        dst = read_be_int(io)

        # Read the rotation matrix
        rvals = [
            read_be_float(io) for _ in 1:9
        ]

        R = permutedims(reshape(rvals, 3, 3))

        # Read translation vector (meters)
        t = [
            read_be_float(io) for _ in 1:3
        ]

        println("Coordinate transformation found!")
        println("Source frame: ", src)
        println("Destination frame: ", dst)
        println("Rotation matrix:")
        display(R)
        println("Translation (meters): ", t)

        # HEAD -> MRI
        if src == 4 && dst == 5
            return R, t

        # MRI -> HEAD (invert)
        elseif src == 5 && dst == 4
            Ri = inv(R)
            return Ri, -Ri * t
        end
    end

    error(
        "No valid head-to-MRI transformation found in: $path"
    )
end

# ==========================================
# 5. READ STANDARD ELECTRODE MONTAGE
# ==========================================

function read_elc_positions(path)

    lines = readlines(path)

    pidx = findfirst(
        line -> strip(line) == "Positions", lines
    )

    lidx = findfirst(
        line -> strip(line) == "Labels", lines
    )

    isnothing(pidx) && error("Positions not found")
    isnothing(lidx) && error("Labels not found")

    xyzlines = filter(
        line -> !isempty(strip(line)),
        lines[(pidx+1):(lidx-1)]
    )

    names = filter(
        line -> !isempty(strip(line)),
        lines[(lidx+1):end]
    )

    length(xyzlines) == length(names) ||
        error("Montage coordinates and labels differ")

    points = Dict{String, Vector{Float64}}()

    for (name, line) in zip(names, xyzlines)

        xyz = parse.(Float64, split(strip(line)))

        length(xyz) == 3 ||
            error("Invalid coordinate for $name")

        points[uppercase(strip(name))] = xyz
    end

    return points

end

# ==========================================
# 6. CONVERT MONTAGE TO HEAD COORDINATES
# ==========================================

function montage_to_head(points)

    lpa = points["LPA"]
    rpa = points["RPA"]
    nas = points["NZ"]

    # Left-to-right axis
    ex = normalize(rpa - lpa)

    # Head-coordinate origin
    origin = lpa + dot(nas - lpa, ex) * ex

    # Anterior and superior axes
    ey = normalize(nas - origin)
    ez = normalize(cross(ex, ey))

    R = permutedims(hcat(ex, ey, ez))

    return Dict(
        name => R * (p - origin)
        for (name, p) in points
    )

end

# ==========================================
# 7. FIND NEAREST SCALP VERTEX
# ==========================================

function closest_vertex(p, vertices)

    best = 1
    best2 = Inf

    for i in axes(vertices, 1)

        d2 =
            (vertices[i, 1] - p[1])^2 +
            (vertices[i, 2] - p[2])^2 +
            (vertices[i, 3] - p[3])^2

        if d2 < best2
            best2 = d2
            best = i
        end
    end

    return best, sqrt(best2)

end

# ==========================================
# 8. LOAD ERP CORE MEASUREMENTS
# ==========================================

for path in (erp_path, surf_path, trans_path)
    isfile(path) || error("Missing input: $path")
end

erp = MAT.matread(erp_path)["ERP"]

labels = uppercase.(
    string.(vec(erp["chanlocs"]["labels"])[1:28])
)

times = vec(erp["times"])

idx = argmin(abs.(times .- time_ms))

values = Float64.(
    vec(erp["bindata"][1:28, idx, condition])
)

println("EEG electrodes: ", length(labels))
println("Selected time: ", times[idx], " ms")

# ==========================================
# 9. LOAD THE TEMPLATE MONTAGE
# ==========================================

if !isfile(montage_path)

    println("Downloading standard_1005 montage...")

    Downloads.download(
        montage_url,
        montage_path
    )

end

montage_native = read_elc_positions(montage_path)
montage_head = montage_to_head(montage_native)

missing = filter(
    name -> !haskey(montage_head, name),
    labels
)

isempty(missing) ||
    error("Missing montage entries: $(join(missing, ", "))")

# ==========================================
# 10. LOAD SCALP AND TRANSFORMATION
# ==========================================

vertices, faces = read_freesurfer_surf(surf_path)

R, t = read_fsaverage_head_to_mri(trans_path)

println("Scalp vertices: ", size(vertices, 1))
println("Scalp faces: ", size(faces, 1))

# ==========================================
# 11. EXPORT SCALP AS OBJ
# ==========================================

open(obj_path, "w") do io

    println(io, "# fsaverage scalp, MRI coordinates, mm")

    for i in axes(vertices, 1)

        @printf(
            io,
            "v %.6f %.6f %.6f\n",
            vertices[i, 1],
            vertices[i, 2],
            vertices[i, 3]
        )

    end

    for i in axes(faces, 1)

        println(
            io,
            "f $(faces[i, 1]) $(faces[i, 2]) $(faces[i, 3])"
        )

    end

end

# ==========================================
# 12. PROJECT ELECTRODES ONTO SCALP
# ==========================================

center = vec(mean(vertices; dims=1))

distances_mm = Float64[]

open(csv_path, "w") do io

    println(
        io,
        "label,x_mm,y_mm,z_mm,voltage_uv,projection_distance_mm"
    )

    for (i, name) in enumerate(labels)

        # Convert mm to meters
        p_head_m = montage_head[name] / 1000.0

        # Head coordinates -> MRI coordinates
        p_mri_mm = 1000.0 .* (
            R * p_head_m + t
        )

        vi, distance_mm = closest_vertex(
            p_mri_mm, vertices
        )

        push!(distances_mm, distance_mm)

        surface_p = vec(vertices[vi, :])

        # Lift marker 2 mm for visibility
        outward = normalize(surface_p - center)

        visible_p = surface_p + 2.0 .* outward

        @printf(
            io,
            "%s,%.6f,%.6f,%.6f,%.6f,%.6f\n",
            name,
            visible_p[1],
            visible_p[2],
            visible_p[3],
            values[i],
            distance_mm
        )

    end

end

# ==========================================
# 13. VALIDATION DIAGNOSTICS
# ==========================================

@printf(
    "Median projection distance: %.2f mm\n",
    median(distances_mm)
)

@printf(
    "Maximum projection distance: %.2f mm\n",
    maximum(distances_mm)
)

if maximum(distances_mm) > 15
    @warn "Some electrodes are >15 mm from the scalp."
end

println("Saved: $obj_path")
println("Saved: $csv_path")

println("Julia-only electrode mapping completed!")
println("Positions use a standard template montage.")
