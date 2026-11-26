using GLMakie
using FileIO
using MeshIO
using DelimitedFiles
using GeometryBasics
using Statistics

# Open an interactive GLMakie window
GLMakie.activate!(inline=false)

# =====================================================
# STEP 1: LOAD THE ANATOMICAL SCALP MESH
# =====================================================

mesh_path = joinpath(@__DIR__, "bem", "scalp_mesh.obj")

if !isfile(mesh_path)
    error("Scalp mesh not found: $mesh_path")
end

scalp_mesh = FileIO.load(mesh_path)
println("Anatomical scalp mesh loaded successfully!")

# =====================================================
# STEP 2: LOAD MAPPED EEG ELECTRODES
# =====================================================

csv_path = joinpath(@__DIR__, "bem", "electrodes_mapped.csv")

if !isfile(csv_path)
    error("Electrode CSV file not found: $csv_path")
end

data, header = readdlm(csv_path, ',', Any, '\n'; header=true)

labels = string.(data[:, 1])
x = Float32.(data[:, 2])
y = Float32.(data[:, 3])
z = Float32.(data[:, 4])
voltages = Float32.(data[:, 5])
distances = Float32.(data[:, 6])

println("Number of EEG electrodes: ", length(labels))
println("Maximum projection distance: ", maximum(distances), " mm")

# =====================================================
# STEP 3: EXTRACT MESH GEOMETRY INFO
# =====================================================

verts = Point3f.(coordinates(scalp_mesh))

xs = Float32[p[1] for p in verts]
ys = Float32[p[2] for p in verts]
zs = Float32[p[3] for p in verts]

xmin, xmax = extrema(xs)
ymin, ymax = extrema(ys)
zmin, zmax = extrema(zs)

cx = mean(xs)
cy = mean(ys)
cz = mean(zs)

center_pt = Point3f(cx, cy, cz)

xspan = xmax - xmin
yspan = ymax - ymin
zspan = zmax - zmin

front_y = ymax   # MRI RAS: +Y = front/anterior

# =====================================================
# STEP 4: HELPERS FOR FACIAL FEATURES
# =====================================================

function offset_from_center(p::Point3f, center::Point3f, d::Float32)
    dx = p[1] - center[1]
    dy = p[2] - center[2]
    dz = p[3] - center[3]
    n = sqrt(dx*dx + dy*dy + dz*dz) + 1f-6
    return Point3f(
        p[1] + d * dx / n,
        p[2] + d * dy / n,
        p[3] + d * dz / n
    )
end

# Project a target point to the front half of the mesh
function project_front_feature(
    xfrac::Float32,
    zfrac::Float32,
    verts,
    center_pt::Point3f,
    xspan::Float32,
    yspan::Float32,
    zspan::Float32,
    front_y::Float32;
    outward::Float32 = 1.5f0
)
    target = Point3f(
        center_pt[1] + xfrac * xspan,
        front_y - 0.04f0 * yspan,
        center_pt[3] + zfrac * zspan
    )

    best_v = verts[1]
    best_d = Inf

    for v in verts
        # Only search the front half of the head
        if v[2] < center_pt[2]
            continue
        end

        dx = v[1] - target[1]
        dy = v[2] - target[2]
        dz = v[3] - target[3]
        d = dx*dx + dy*dy + dz*dz

        if d < best_d
            best_d = d
            best_v = v
        end
    end

    return offset_from_center(best_v, center_pt, outward)
end

function projected_curve(
    xfracs,
    zfun;
    outward::Float32 = 1.2f0
)
    pts = Point3f[]
    for xf in xfracs
        p = project_front_feature(
            Float32(xf),
            Float32(zfun(xf)),
            verts, center_pt,
            xspan, yspan, zspan, front_y;
            outward = outward
        )
        push!(pts, p)
    end
    return pts
end

# =====================================================
# STEP 5: CREATE THE 3D FIGURE
# =====================================================

fig = Figure(size=(1150, 900))

ax = Axis3(
    fig[1, 1],
    title="3D EEG Electrode Mapping - fsaverage",
    aspect=:data,
    viewmode=:fit,
    azimuth=pi/2,
    elevation=0.2
)

# =====================================================
# STEP 6: DISPLAY ANATOMICAL HEAD
# =====================================================

mesh!(
    ax,
    scalp_mesh,
    color = RGBf(0.87, 0.74, 0.67),   # skin-like tone
    shading = true,
    diffuse = Vec3f(0.95, 0.95, 0.95),
    specular = Vec3f(0.12, 0.12, 0.12),
    shininess = 16f0
)

# =====================================================
# STEP 7: ADD FACIAL FEATURES (DECORATIVE LAYER)
# =====================================================

# ---- Eyes ----
left_eye  = project_front_feature(-0.10f0, 0.13f0,
    verts, center_pt, xspan, yspan, zspan, front_y; outward=2.0f0)

right_eye = project_front_feature( 0.10f0, 0.13f0,
    verts, center_pt, xspan, yspan, zspan, front_y; outward=2.0f0)

scatter!(
    ax,
    [left_eye[1], right_eye[1]],
    [left_eye[2], right_eye[2]],
    [left_eye[3], right_eye[3]],
    color = RGBAf(0.08, 0.08, 0.08, 1.0),
    markersize = 20
)

# small white highlights
scatter!(
    ax,
    [left_eye[1] + 1.5f0, right_eye[1] + 1.5f0],
    [left_eye[2] + 0.5f0, right_eye[2] + 0.5f0],
    [left_eye[3] + 0.8f0, right_eye[3] + 0.8f0],
    color = :white,
    markersize = 5
)

# ---- Eyebrows ----
left_brow_pts = projected_curve(
    range(-0.17f0, -0.04f0, length=24),
    x -> 0.19f0 - 2.0f0 * (x + 0.105f0)^2;
    outward = 1.8f0
)

right_brow_pts = projected_curve(
    range(0.04f0, 0.17f0, length=24),
    x -> 0.19f0 - 2.0f0 * (x - 0.105f0)^2;
    outward = 1.8f0
)

lines!(
    ax,
    [p[1] for p in left_brow_pts],
    [p[2] for p in left_brow_pts],
    [p[3] for p in left_brow_pts],
    color = RGBAf(0.20, 0.10, 0.06, 0.95),
    linewidth = 4
)

lines!(
    ax,
    [p[1] for p in right_brow_pts],
    [p[2] for p in right_brow_pts],
    [p[3] for p in right_brow_pts],
    color = RGBAf(0.20, 0.10, 0.06, 0.95),
    linewidth = 4
)

# ---- Nose bridge ----
nose_bridge_pts = [
    project_front_feature(0.0f0, zf,
        verts, center_pt, xspan, yspan, zspan, front_y;
        outward = 0.9f0)
    for zf in range(0.10f0, -0.01f0, length=18)
]

lines!(
    ax,
    [p[1] for p in nose_bridge_pts],
    [p[2] for p in nose_bridge_pts],
    [p[3] for p in nose_bridge_pts],
    color = RGBAf(0.55, 0.40, 0.35, 0.85),
    linewidth = 3
)

# ---- Nose tip ----
nose_tip_pts = projected_curve(
    range(-0.035f0, 0.035f0, length=16),
    x -> -0.015f0 + 5.0f0 * x^2;
    outward = 1.0f0
)

lines!(
    ax,
    [p[1] for p in nose_tip_pts],
    [p[2] for p in nose_tip_pts],
    [p[3] for p in nose_tip_pts],
    color = RGBAf(0.50, 0.35, 0.30, 0.85),
    linewidth = 3
)

# ---- Mouth ----
mouth_pts = projected_curve(
    range(-0.13f0, 0.13f0, length=30),
    x -> -0.16f0 + 0.025f0 * (1.0f0 - (x / 0.13f0)^2);
    outward = 1.2f0
)

lines!(
    ax,
    [p[1] for p in mouth_pts],
    [p[2] for p in mouth_pts],
    [p[3] for p in mouth_pts],
    color = RGBAf(0.50, 0.12, 0.12, 0.95),
    linewidth = 4
)

# =====================================================
# STEP 8: DISPLAY EEG ELECTRODES
# =====================================================

electrode_plot = scatter!(
    ax,
    x, y, z,
    color = voltages,
    colormap = :viridis,
    colorrange = extrema(voltages),
    markersize = 17,
    strokecolor = :black,
    strokewidth = 1
)

# =====================================================
# STEP 9: ADD IMPORTANT ELECTRODE LABELS
# =====================================================

important_labels = Set([
    "FP1", "FP2", "FZ", "CZ", "PZ",
    "C3", "C4", "O1", "O2"
])

for i in eachindex(labels)
    if uppercase(labels[i]) in important_labels
        text!(
            ax,
            [Point3f(x[i], y[i], z[i])],
            text = [labels[i]],
            fontsize = 13,
            color = :black,
            align = (:center, :bottom)
        )
    end
end

# =====================================================
# STEP 10: ADD COLORBAR
# =====================================================

Colorbar(
    fig[1, 2],
    electrode_plot,
    label = "Amplitude (μV)"
)

hidedecorations!(ax)
hidespines!(ax)

# =====================================================
# STEP 11: VIEW BUTTONS
# =====================================================

controls = fig[2, 1] = GridLayout()

front_btn = controls[1, 1] = Button(fig, label="Front")
back_btn = controls[1, 2] = Button(fig, label="Back")
left_btn = controls[1, 3] = Button(fig, label="Left")
right_btn = controls[1, 4] = Button(fig, label="Right")
top_btn = controls[1, 5] = Button(fig, label="Top")

on(front_btn.clicks) do _
    ax.azimuth[] = pi/2
    ax.elevation[] = 0.2
end

on(back_btn.clicks) do _
    ax.azimuth[] = -pi/2
    ax.elevation[] = 0.2
end

on(left_btn.clicks) do _
    ax.azimuth[] = pi
    ax.elevation[] = 0.2
end

on(right_btn.clicks) do _
    ax.azimuth[] = 0.0
    ax.elevation[] = 0.2
end

on(top_btn.clicks) do _
    ax.azimuth[] = pi/2
    ax.elevation[] = pi/2 - 0.01
end

rotate_left_btn = controls[2, 2] = Button(fig, label="Rotate Left")
rotate_right_btn = controls[2, 4] = Button(fig, label="Rotate Right")

on(rotate_left_btn.clicks) do _
    ax.azimuth[] -= pi/12
end

on(rotate_right_btn.clicks) do _
    ax.azimuth[] += pi/12
end

# =====================================================
# STEP 12: DISPLAY
# =====================================================

display(GLMakie.Screen(), fig)

println("Interactive anatomical EEG visualization with facial details is ready!")