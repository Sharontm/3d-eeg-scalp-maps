
using GLMakie
GLMakie.activate!(inline=false)
using MAT
using LinearAlgebra

# =====================================================
# STEP 1: LOAD THE ERP CORE DATASET
# =====================================================

file_path = joinpath(
    @__DIR__, "erp_data", "erpcore_10_P3.erp"
)

erp = MAT.matread(file_path)["ERP"]

chanlocs = erp["chanlocs"]

n_eeg = 28
labels = vec(chanlocs["labels"])[1:n_eeg]

# Convert values from the MATLAB structure to numbers
function as_float(x)
    x isa Number && return Float64(x)
    return Float64(only(vec(x)))
end

x = [as_float(chanlocs["X"][i]) for i in 1:n_eeg]
y = [as_float(chanlocs["Y"][i]) for i in 1:n_eeg]
z = [as_float(chanlocs["Z"][i]) for i in 1:n_eeg]

# Select voltage values at approximately 300 ms
times = vec(erp["times"])
time_index = argmin(abs.(times .- 300))

values = Float64.(
    vec(erp["bindata"][1:n_eeg, time_index, 1])
)

# =====================================================
# STEP 2: CREATE A SIMPLIFIED HUMAN HEAD
# =====================================================

# Wrap angles into the range -pi to pi
wrap_angle(a) = atan(sin(a), cos(a))

# Returns a position on our head-shaped surface
function head_point(theta, phi)

    s = sin(phi)
    c = cos(phi)

    # Narrow the lower portion towards the chin
    lower = max(-c, 0.0)
    width = 1.0 - 0.25 * lower^1.5

    # Ellipsoidal skull
    hx = 1.0 * s * cos(theta) * width
    hy = 0.86 * s * sin(theta) * width
    hz = 1.2 * c

    # Add a simplified nose pointing forward (+X)
    nose = 0.25 * exp(
        -0.5 * (wrap_angle(theta) / 0.18)^2
        -0.5 * ((c + 0.38) / 0.15)^2
    )

    hx += nose

    # Add approximate ears on both sides
    left_ear = exp(
        -0.5 * (wrap_angle(theta - pi/2) / 0.18)^2
        -0.5 * ((c + 0.35) / 0.20)^2
    )

    right_ear = exp(
        -0.5 * (wrap_angle(theta + pi/2) / 0.18)^2
        -0.5 * ((c + 0.35) / 0.20)^2
    )

    hy += 0.16 * (left_ear - right_ear)

    return hx, hy, hz
end

# Generate surface points
theta = range(0, 2pi, length=220)
phi = range(0, pi, length=160)

X = zeros(length(phi), length(theta))
Y = similar(X)
Z = similar(X)

for i in eachindex(phi)
    for j in eachindex(theta)
        X[i, j], Y[i, j], Z[i, j] =
            head_point(theta[j], phi[i])
    end
end

# =====================================================
# STEP 3: MAP ELECTRODES ONTO THE HEAD
# =====================================================

elec_x = Float64[]
elec_y = Float64[]
elec_z = Float64[]

for i in 1:n_eeg

    # Normalize the original EEG coordinates
    p = normalize([x[i], y[i], z[i]])

    # Convert direction into spherical angles
    electrode_theta = atan(p[2], p[1])
    electrode_phi = acos(clamp(p[3], -1.0, 1.0))

    # Project onto our new head surface
    px, py, pz = head_point(
        electrode_theta, electrode_phi
    )

    # Slightly lift markers so they stay visible
    push!(elec_x, px * 1.015)
    push!(elec_y, py * 1.015)
    push!(elec_z, pz * 1.015)
end

# =====================================================
# STEP 4: CREATE INTERACTIVE 3D VISUALIZATION
# =====================================================

fig = Figure(size=(1000, 800))

ax = Axis3(
    fig[1, 1],
    title="3D EEG Electrode Mapping",
    aspect=:data,
    viewmode=:fit,
    azimuth=0.0,
    elevation=0.25
)

# Draw head surface
surface!(
    ax, X, Y, Z,
    color=fill(RGBf(0.82, 0.84, 0.86), size(X)),
    shading=true
)

# Draw electrodes, colored by measured voltage
electrode_plot = scatter!(
    ax,
    elec_x, elec_y, elec_z,
    color=values,
    colormap=:viridis,
    colorrange=extrema(values),
    markersize=18,
    strokecolor=:black,
    strokewidth=1
)

# Hide coordinate axes and bounding box
hidedecorations!(ax)
hidespines!(ax)

# Voltage colorbar
Colorbar(
    fig[1, 2],
    electrode_plot,
    label="Amplitude (μV)"
)


# =====================================================
# STEP 5: ADD INTERACTIVE VIEW BUTTONS
# =====================================================

# Create a row of buttons below the head
controls = fig[2, 1] = GridLayout()

front_btn = controls[1, 1] = Button(fig, label="Front")
back_btn  = controls[1, 2] = Button(fig, label="Back")
left_btn  = controls[1, 3] = Button(fig, label="Left")
right_btn = controls[1, 4] = Button(fig, label="Right")
top_btn   = controls[1, 5] = Button(fig, label="Top")

# Buttons for rotating incrementally
rotate_left_btn = controls[2, 2] =
    Button(fig, label="Rotate Left")

rotate_right_btn = controls[2, 4] =
    Button(fig, label="Rotate Right")

# Front view
on(front_btn.clicks) do _
    ax.azimuth[] = 0.0
    ax.elevation[] = 0.15
end

# Back view
on(back_btn.clicks) do _
    ax.azimuth[] = pi
    ax.elevation[] = 0.15
end

# Left-side view
on(left_btn.clicks) do _
    ax.azimuth[] = pi / 2
    ax.elevation[] = 0.15
end

# Right-side view
on(right_btn.clicks) do _
    ax.azimuth[] = -pi / 2
    ax.elevation[] = 0.15
end

# Top view
on(top_btn.clicks) do _
    ax.azimuth[] = 0.0
    ax.elevation[] = pi / 2 - 0.01
end

# Rotate 15 degrees left
on(rotate_left_btn.clicks) do _
    ax.azimuth[] -= pi / 12
end

# Rotate 15 degrees right
on(rotate_right_btn.clicks) do _
    ax.azimuth[] += pi / 12
end

# Save initial view and open interactive window
output_path = joinpath(
    @__DIR__, "result/eeg_head_electrodes.png"
)

display(GLMakie.Screen(), fig)

println("Mapped ", n_eeg, " EEG electrodes.")
println("Selected time: ", times[time_index], " ms")
println("Saved image to: ", output_path)
