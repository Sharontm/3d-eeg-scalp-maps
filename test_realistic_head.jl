
using GLMakie
using FileIO
using MeshIO

GLMakie.activate!(inline=false)

# ==========================================
# 1. LOAD THE REALISTIC HEAD MODEL
# ==========================================

head_path = joinpath(
    @__DIR__,
    "head_model",
    "realistic_head.stl"
)

isfile(head_path) || error(
    "Head model not found: $head_path"
)

head_mesh = FileIO.load(head_path)

println("Realistic head mesh loaded!")

# ==========================================
# 2. CREATE THE INTERACTIVE 3D SCENE
# ==========================================

fig = Figure(
    size=(1100, 850),
    backgroundcolor=:white
)

ax = Axis3(
    fig[1, 1],
    title="Realistic 3D Human Head",
    aspect=:data,
    viewmode=:fit,
    azimuth=pi/2,
    elevation=0.2,
    perspectiveness=0.4
)

# ==========================================
# 3. RENDER THE SCULPTED MODEL
# ==========================================

mesh!(
    ax,
    head_mesh,
    color=RGBf(0.78, 0.80, 0.84),
    shading=true
)

hidedecorations!(ax)
hidespines!(ax)

# ==========================================
# 4. ADD INTERACTIVE CAMERA BUTTONS
# ==========================================

controls = fig[2, 1] = GridLayout()

# Camera angles (we will label the actual
# anatomical views after checking orientation)
for (i, angle) in enumerate((0, pi/2, pi, 3pi/2))

    btn = controls[1, i] = Button(
        fig,
        label="$(90 * (i-1))°"
    )

    on(btn.clicks) do _
        ax.azimuth[] = angle
        ax.elevation[] = 0.2
    end
end

top_btn = controls[1, 5] = Button(
    fig, label="Top"
)

on(top_btn.clicks) do _
    ax.elevation[] = pi/2 - 0.01
end

left_btn = controls[2, 2] = Button(
    fig, label="Rotate Left"
)

right_btn = controls[2, 4] = Button(
    fig, label="Rotate Right"
)

on(left_btn.clicks) do _
    ax.azimuth[] -= pi/12
end

on(right_btn.clicks) do _
    ax.azimuth[] += pi/12
end

# ==========================================
# 5. DISPLAY
# ==========================================

display(GLMakie.Screen(), fig)

println("Interactive realistic head is ready!")
