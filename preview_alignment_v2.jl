
using GLMakie
using FileIO
using MeshIO
using GeometryBasics
using DelimitedFiles
using LinearAlgebra
using Statistics
using Printf
using TOML

GLMakie.activate!(inline=false)

# =====================================================
# 1. LOAD THE TWO HEAD MODELS
# =====================================================

root = @__DIR__

ref_path = joinpath(root, "bem", "scalp_mesh.obj")
sculpt_path = joinpath(root, "head_model", "realistic_head.stl")
electrode_path = joinpath(root, "bem", "electrodes_mapped.csv")

for file in (ref_path, sculpt_path, electrode_path)
    isfile(file) || error("Missing file: $file")
end

ref_mesh = FileIO.load(ref_path)
sculpt_mesh = FileIO.load(sculpt_path)

ref_points = collect(GeometryBasics.coordinates(ref_mesh))
sculpt_points = collect(GeometryBasics.coordinates(sculpt_mesh))

function bounds(points)
    lo = [minimum(p[k] for p in points) for k in 1:3]
    hi = [maximum(p[k] for p in points) for k in 1:3]
    return Float64.(lo), Float64.(hi)
end

ref_lo, ref_hi = bounds(ref_points)
sculpt_lo, sculpt_hi = bounds(sculpt_points)

# Estimate size from the upper head, excluding much
# of the sculpted model's neck and shoulders.
sculpt_cut = sculpt_lo[3] + 0.48 * (sculpt_hi[3] - sculpt_lo[3])
ref_cut = ref_lo[3] + 0.35 * (ref_hi[3] - ref_lo[3])

sculpt_upper = [p for p in sculpt_points if p[3] > sculpt_cut]
ref_upper = [p for p in ref_points if p[3] > ref_cut]

length(sculpt_upper) > 100 || error("Upper sculpt region not found")
length(ref_upper) > 100 || error("Upper fsaverage region not found")

sculpt_head_lo, sculpt_head_hi = bounds(sculpt_upper)
ref_head_lo, ref_head_hi = bounds(ref_upper)

sculpt_center = (sculpt_head_lo .+ sculpt_head_hi) ./ 2
ref_center = (ref_head_lo .+ ref_head_hi) ./ 2

ref_area = (ref_head_hi[1] - ref_head_lo[1]) *
           (ref_head_hi[2] - ref_head_lo[2])

sculpt_area = (sculpt_head_hi[1] - sculpt_head_lo[1]) *
              (sculpt_head_hi[2] - sculpt_head_lo[2])

base_scale = sqrt(ref_area / sculpt_area)

# =====================================================
# 2. LOAD EEG ELECTRODES
# =====================================================

data, _ = readdlm(
    electrode_path, ',', Any, '\n'; header=true
)

labels = string.(data[:, 1])

ex = Float32.(data[:, 2])
ey = Float32.(data[:, 3])
ez = Float32.(data[:, 4])
voltage = Float32.(data[:, 5])

# =====================================================
# 3. CREATE REGISTRATION FIGURE
# =====================================================

fig = Figure(size=(1250, 930))

ax = Axis3(
    fig[1, 1],
    title="fsaverage ↔ Realistic Head | Alignment Preview",
    aspect=:data,
    viewmode=:fit,
    azimuth=pi/2,
    elevation=0.2
)

# Cyan = fsaverage reference
mesh!(
    ax, ref_mesh,
    color=RGBAf(0.12, 0.75, 0.93, 0.28),
    transparency=true
)

# Grey = realistic head
sculpt_plot = mesh!(
    ax, sculpt_mesh,
    color=RGBAf(0.76, 0.76, 0.80, 0.85),
    transparency=true
)

# EEG electrodes remain fixed on fsaverage
scatter!(
    ax, ex, ey, ez,
    color=voltage,
    colorrange=extrema(voltage),
    colormap=:viridis,
    markersize=10,
    strokecolor=:black,
    strokewidth=0.5
)

hidedecorations!(ax)
hidespines!(ax)

# =====================================================
# 4. TRANSFORMATION PARAMETERS
# =====================================================

# X, Y, Z rotations in degrees.
angles_deg = [0.0, 0.0, 180.0]

# Translation offsets in millimeters.
shift_mm = [0.0, 0.0, 0.0]

scale_adjustment = Ref(1.0)

# Restore previously saved parameters if available.
saved_path = joinpath(root, "registration_alignment.toml")

if isfile(saved_path)
    saved = TOML.parsefile(saved_path)

    angles_deg .= Float64.(saved["rotation_xyz_deg"])
    shift_mm .= Float64.(saved["shift_mm"])

    scale_adjustment[] =
        Float64(saved["scale"]) / base_scale

    println("Restored previous alignment parameters.")
end

# Set the pivot around the sculpted head's center.
origin!(sculpt_plot, Float32.(sculpt_center)...)

function rotation_matrix(angles)

    ax, ay, az = deg2rad.(angles)

    Rx = [
        1.0 0.0 0.0;
        0.0 cos(ax) -sin(ax);
        0.0 sin(ax) cos(ax)
    ]

    Ry = [
        cos(ay) 0.0 sin(ay);
        0.0 1.0 0.0;
        -sin(ay) 0.0 cos(ay)
    ]

    Rz = [
        cos(az) -sin(az) 0.0;
        sin(az) cos(az) 0.0;
        0.0 0.0 1.0
    ]

    return Rz * Ry * Rx
end

# =====================================================
# 5. ROUGH SURFACE FIT MEASUREMENT
# =====================================================

# Sample upper-head vertices for responsiveness.
stride = max(1, cld(length(sculpt_upper), 350))
sampled_sculpt = sculpt_upper[1:stride:end]

function median_nearest_distance(R, scale, target)

    distances = Float64[]

    for p in sampled_sculpt

        world = target .+ scale .* (
            R * (
                Float64[p[1], p[2], p[3]] .-
                sculpt_center
            )
        )

        best2 = Inf

        for q in ref_points
            d2 =
                (world[1] - q[1])^2 +
                (world[2] - q[2])^2 +
                (world[3] - q[3])^2

            best2 = min(best2, d2)
        end

        push!(distances, sqrt(best2))
    end

    return median(distances)
end

status = Observable("Adjust the grey head to match fsaverage.")

Label(fig[4, 1], status, fontsize=15)

# =====================================================
# 6. UPDATE THE REALISTIC HEAD TRANSFORM
# =====================================================

function update_alignment!()

    s = base_scale * scale_adjustment[]
    target = ref_center .+ shift_mm

    # Combined X, Y, Z rotation
    q = (
        GLMakie.Makie.qrotation(
            Vec3f(0, 0, 1),
            Float32(deg2rad(angles_deg[3]))
        ) *
        GLMakie.Makie.qrotation(
            Vec3f(0, 1, 0),
            Float32(deg2rad(angles_deg[2]))
        ) *
        GLMakie.Makie.qrotation(
            Vec3f(1, 0, 0),
            Float32(deg2rad(angles_deg[1]))
        )
    )

    scale!(sculpt_plot, Float32(s), Float32(s), Float32(s))

    GLMakie.Makie.rotate!(sculpt_plot, q)

    translate!(
        sculpt_plot,
        Float32.(target .- sculpt_center)...
    )

    # Approximate surface agreement
    md = median_nearest_distance(
        rotation_matrix(angles_deg), s, target
    )

    status[] = @sprintf(
        "Rotation X/Y/Z: %.0f° / %.0f° / %.0f° | Scale: %.4f | Shift: [%.0f, %.0f, %.0f] mm | Rough surface gap: %.1f mm",
        angles_deg[1], angles_deg[2], angles_deg[3],
        s, shift_mm[1], shift_mm[2], shift_mm[3], md
    )
end

# Keep the display focused on the head.
xlims!(ax, ref_lo[1]-25, ref_hi[1]+25)
ylims!(ax, ref_lo[2]-25, ref_hi[2]+25)
zlims!(ax, ref_lo[3]-25, ref_hi[3]+25)

# =====================================================
# 7. ROTATION BUTTONS (ALL THREE AXES)
# =====================================================

controls = fig[2, 1] = GridLayout()

rotations = [
    (1, -5.0, "Tilt X -5°"),
    (1, 5.0, "Tilt X +5°"),
    (2, -5.0, "Tilt Y -5°"),
    (2, 5.0, "Tilt Y +5°"),
    (3, -5.0, "Turn Z -5°"),
    (3, 5.0, "Turn Z +5°")
]

for (j, (axis_index, step, name)) in enumerate(rotations)

    btn = controls[1, j] = Button(fig, label=name)

    on(btn.clicks) do _
        angles_deg[axis_index] += step
        update_alignment!()
    end
end

# =====================================================
# 8. TRANSLATION BUTTONS
# =====================================================

translations = [
    (1, -3.0, "X -3mm"),
    (1, 3.0, "X +3mm"),
    (2, -3.0, "Y -3mm"),
    (2, 3.0, "Y +3mm"),
    (3, -3.0, "Z -3mm"),
    (3, 3.0, "Z +3mm")
]

for (j, (axis_index, step, name)) in enumerate(translations)

    btn = controls[2, j] = Button(fig, label=name)

    on(btn.clicks) do _
        shift_mm[axis_index] += step
        update_alignment!()
    end
end

# =====================================================
# 9. SCALE BUTTONS
# =====================================================

smaller = controls[3, 1] =
    Button(fig, label="Scale -2%")

larger = controls[3, 2] =
    Button(fig, label="Scale +2%")

on(smaller.clicks) do _
    scale_adjustment[] *= 0.98
    update_alignment!()
end

on(larger.clicks) do _
    scale_adjustment[] *= 1.02
    update_alignment!()
end

# =====================================================
# 10. CAMERA VIEW BUTTONS
# =====================================================

views = [
    ("Front", pi/2, 0.15),
    ("Side", 0.0, 0.15),
    ("Back", -pi/2, 0.15),
    ("Top", pi/2, pi/2-0.01)
]

for (j, (name, az, el)) in enumerate(views)

    btn = controls[3, j+2] =
        Button(fig, label=name)

    on(btn.clicks) do _
        ax.azimuth[] = az
        ax.elevation[] = el
    end
end

# =====================================================
# 11. SAVE ALIGNMENT PARAMETERS
# =====================================================

save_btn = Button(fig, label="Save Alignment")

fig[3, 1] = save_btn

on(save_btn.clicks) do _

    s = base_scale * scale_adjustment[]

    R = rotation_matrix(angles_deg)
    target = ref_center .+ shift_mm

    translation =
        target .- s .* (R * sculpt_center)

    # Complete affine transformation matrix
    A = Matrix{Float64}(I, 4, 4)

    A[1:3, 1:3] .= s .* R
    A[1:3, 4] .= translation

    path = joinpath(
        root, "registration_alignment.toml"
    )

    open(path, "w") do io

        TOML.print(io, Dict(
            "status" => "VISUAL_PREVIEW_ONLY_NOT_VALIDATED",
            "rotation_xyz_deg" => copy(angles_deg),
            "scale" => s,
            "sculpt_pivot" => copy(sculpt_center),
            "fsaverage_target_center" => collect(target),
            "shift_mm" => copy(shift_mm),
            "affine_4x4_rows" =>
                [collect(A[i, :]) for i in 1:4]
        ))

    end

    println("Saved alignment parameters to: ", path)
end

# =====================================================
# 12. DISPLAY
# =====================================================

update_alignment!()

display(GLMakie.Screen(), fig)
