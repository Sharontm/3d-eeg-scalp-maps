
using GLMakie
using FileIO
using MeshIO
using GeometryBasics
using DelimitedFiles
using Statistics

GLMakie.activate!(inline=false)

root = @__DIR__

reference_path = joinpath(
    root, "bem", "scalp_mesh.obj"
)

realistic_path = joinpath(
    root, "head_model", "realistic_head.stl"
)

positions_path = joinpath(
    root, "bem", "electrodes_mapped.csv"
)

for p in (reference_path, realistic_path, positions_path)
    isfile(p) || error("Missing file: $p")
end

# ==========================================
# 1. LOAD BOTH HEAD MODELS
# ==========================================

ref_mesh = FileIO.load(reference_path)
real_mesh = FileIO.load(realistic_path)

ref_vertices = collect(coordinates(ref_mesh))
real_vertices = collect(coordinates(real_mesh))

function bbox(points)
    return (
        [minimum(p[k] for p in points) for k in 1:3],
        [maximum(p[k] for p in points) for k in 1:3]
    )
end

# Estimate head bounds without relying on
# the sculpt's neck and shoulders.
real_lo, real_hi = bbox(real_vertices)

cutoff = real_lo[3] +
    0.45 * (real_hi[3] - real_lo[3])

head_region = [
    p for p in real_vertices if p[3] >= cutoff
]

length(head_region) > 100 ||
    error("Upper head region not found")

head_lo, head_hi = bbox(head_region)
ref_lo, ref_hi = bbox(ref_vertices)

real_center = (head_lo .+ head_hi) ./ 2
ref_center = (ref_lo .+ ref_hi) ./ 2

base_scale =
    (ref_hi[1] - ref_lo[1]) /
    (head_hi[1] - head_lo[1])

println("Initial scale: ", base_scale)

# ==========================================
# 2. LOAD ELECTRODE POSITIONS
# ==========================================

data, _ = readdlm(
    positions_path, ',', Any, '\n'; header=true
)

labels = string.(data[:, 1])

ex = Float32.(data[:, 2])
ey = Float32.(data[:, 3])
ez = Float32.(data[:, 4])

values = Float32.(data[:, 5])

# ==========================================
# 3. DISPLAY REGISTRATION PREVIEW
# ==========================================

fig = Figure(size=(1200, 850))

ax = Axis3(
    fig[1, 1],
    title="Realistic Head - Registration Preview",
    aspect=:data,
    viewmode=:fit,
    azimuth=pi/2,
    elevation=0.25
)

# Reference fsaverage surface
mesh!(
    ax,
    ref_mesh,
    color=RGBAf(0.08, 0.65, 0.95, 0.22),
    transparency=true
)

# Realistic sculpted head
real_plot = mesh!(
    ax,
    real_mesh,
    color=RGBAf(0.76, 0.78, 0.82, 0.83),
    transparency=true
)

# Original fsaverage-mapped electrodes
scatter!(
    ax,
    ex, ey, ez,
    markersize=12,
    color=values,
    colorrange=extrema(values),
    colormap=:viridis,
    strokecolor=:black,
    strokewidth=0.5
)

hidedecorations!(ax)
hidespines!(ax)

# ==========================================
# 4. ADJUSTABLE HEAD TRANSFORMATION
# ==========================================

# Initial rotation is only a guess.
angle_deg = Ref(180.0)
scale_factor = Ref(1.0)

# Translation adjustments in millimeters
shift = [0.0, 0.0, 0.0]

origin!(real_plot, Float32.(real_center)...)

function update_realistic_transform!()

    s = Float32(base_scale * scale_factor[])

    scale!(real_plot, s, s, s)

    GLMakie.Makie.rotate!(
        real_plot,
        Vec3f(0, 0, 1),
        Float32(deg2rad(angle_deg[]))
    )

    delta = Float32.(
        ref_center .- real_center .+ shift
    )

    translate!(real_plot, delta...)

    println(
        "Rotation: ", angle_deg[],
        "°, Scale: ", round(s, digits=4),
        ", Shift: ", shift
    )
end

update_realistic_transform!()

# Focus on the head region
xlims!(ax, ref_lo[1]-30, ref_hi[1]+30)
ylims!(ax, ref_lo[2]-30, ref_hi[2]+30)
zlims!(ax, ref_lo[3]-30, ref_hi[3]+30)

# ==========================================
# 5. INTERACTIVE ALIGNMENT BUTTONS
# ==========================================

controls = fig[2, 1] = GridLayout()

rotminus = controls[1, 1] =
    Button(fig, label="Head -15°")

rotplus = controls[1, 2] =
    Button(fig, label="Head +15°")

smaller = controls[1, 3] =
    Button(fig, label="Scale -5%")

larger = controls[1, 4] =
    Button(fig, label="Scale +5%")

on(rotminus.clicks) do _
    angle_deg[] -= 15
    update_realistic_transform!()
end

on(rotplus.clicks) do _
    angle_deg[] += 15
    update_realistic_transform!()
end

on(smaller.clicks) do _
    scale_factor[] *= 0.95
    update_realistic_transform!()
end

on(larger.clicks) do _
    scale_factor[] *= 1.05
    update_realistic_transform!()
end

# Move sculpted head along X, Y or Z
for (j, (axis, step, label)) in enumerate([
    (1, -5.0, "X -5"),
    (1,  5.0, "X +5"),
    (2, -5.0, "Y -5"),
    (2,  5.0, "Y +5"),
    (3, -5.0, "Z -5"),
    (3,  5.0, "Z +5")
])

    btn = controls[2, j] =
        Button(fig, label=label)

    on(btn.clicks) do _
        shift[axis] += step
        update_realistic_transform!()
    end

end

# ==========================================
# 6. SAVE THE ALIGNMENT PARAMETERS
# ==========================================

save_btn = controls[3, 3] =
    Button(fig, label="Save Preview Parameters")

on(save_btn.clicks) do _

    path = joinpath(
        root, "registration_preview_parameters.txt"
    )

    open(path, "w") do io

        println(io, "rotation_z_deg=$(angle_deg[])")

        println(
            io,
            "uniform_scale=$(base_scale * scale_factor[])"
        )

        println(
            io,
            "origin_stl=$(join(real_center, ","))"
        )

        println(
            io,
            "translation_mm=$(join(ref_center .- real_center .+ shift, ","))"
        )

        println(
            io,
            "STATUS=VISUAL_PREVIEW_ONLY_NOT_VALIDATED"
        )
    end

    println("Saved parameters: $path")

end

Label(
    fig[3, 1],
    "Grey: sculpted head | Cyan: fsaverage | Dots: EEG electrodes",
    fontsize=15
)

display(GLMakie.Screen(), fig)
