
using GLMakie
using MAT
using LinearAlgebra

# ============================================================
# STEP 1: LOAD THE ERP CORE DATASET
# ============================================================

file_path = joinpath(
    @__DIR__,
    "erp_data",
    "erpcore_10_P3.erp"
)

erp = MAT.matread(file_path)["ERP"]

# Select the time and experimental condition
time_ms = 300
condition = 1  # 1 = Rare, Correct; 2 = Frequent, Correct

times = vec(erp["times"])
time_index = argmin(abs.(times .- time_ms))

println("Selected time: ", times[time_index], " ms")


# ============================================================
# STEP 2: EXTRACT EEG ELECTRODES AND VOLTAGES
# ============================================================

# This dataset contains 28 scalp EEG channels
# followed by 7 non-scalp channels.
n_eeg = 28

chanlocs = erp["chanlocs"]

# Handle scalar numbers stored in MATLAB structures
function as_float(x)
    if x isa Number
        return Float64(x)
    else
        return Float64(only(vec(x)))
    end
end

labels = vec(chanlocs["labels"])[1:n_eeg]

# Extract 3D electrode positions
x = [as_float(chanlocs["X"][i]) for i in 1:n_eeg]
y = [as_float(chanlocs["Y"][i]) for i in 1:n_eeg]
z = [as_float(chanlocs["Z"][i]) for i in 1:n_eeg]

# Extract measured voltages at the chosen time
values = Float64.(
    vec(erp["bindata"][1:n_eeg, time_index, condition])
)

println("Number of EEG electrodes: ", length(values))


# ============================================================
# STEP 3: NORMALIZE ELECTRODE POSITIONS
# ============================================================

# Project electrode coordinates onto a unit sphere
electrodes = [
    normalize([x[i], y[i], z[i]])
    for i in 1:n_eeg
]


# ============================================================
# STEP 4: INTERPOLATE VOLTAGES ON THE SCALP
# ============================================================

# Inverse Distance Weighting using angular distance
function interpolate_voltage(point, electrodes, values)

    distances = [
        acos(clamp(dot(point, electrode), -1.0, 1.0))
        for electrode in electrodes
    ]

    nearest = argmin(distances)

    # Return the exact voltage at an electrode position
    if distances[nearest] < 1e-8
        return values[nearest]
    end

    # Nearby electrodes have more influence
    weights = 1.0 ./ (distances .^ 4 .+ 1e-12)

    return sum(weights .* values) / sum(weights)
end


# ============================================================
# STEP 5: CREATE A 3D SCALP SURFACE
# ============================================================

# Generate points on the upper part of a sphere
theta = range(0, 2pi, length=160)
phi = range(0, pi/2 + 0.12, length=90)

X = zeros(length(phi), length(theta))
Y = zeros(length(phi), length(theta))
Z = zeros(length(phi), length(theta))
V = zeros(length(phi), length(theta))

for i in eachindex(phi)
    for j in eachindex(theta)

        # Convert spherical coordinates to Cartesian
        px = sin(phi[i]) * cos(theta[j])
        py = sin(phi[i]) * sin(theta[j])
        pz = cos(phi[i])

        point = [px, py, pz]

        X[i, j] = px
        Y[i, j] = py
        Z[i, j] = pz

        # Estimate voltage at this scalp location
        V[i, j] = interpolate_voltage(
            point, electrodes, values
        )
    end
end


# ============================================================
# STEP 6: VISUALIZE THE 3D TOPOPLOT
# ============================================================

fig = Figure(size=(1000, 800))

ax = Axis3(
    fig[1, 1],
    title="3D EEG Scalp Topoplot - P3 at $(round(times[time_index], digits=1)) ms",
    aspect=:data,
    azimuth=1.0,
    elevation=0.5
)

# Use a symmetric voltage color scale
max_voltage = maximum(abs.(values))
color_limits = (-max_voltage, max_voltage)

# Display the interpolated scalp surface
scalp_plot = surface!(
    ax,
    X, Y, Z,
    color=V,
    colormap=:RdBu,
    colorrange=color_limits
)

# Display electrode locations on the surface
scatter!(
    ax,
    [p[1] * 1.012 for p in electrodes],
    [p[2] * 1.012 for p in electrodes],
    [p[3] * 1.012 for p in electrodes],
    color=:black,
    markersize=8
)

# Remove the coordinate axes
hidedecorations!(ax)

# Add the voltage colorbar
Colorbar(
    fig[1, 2],
    scalp_plot,
    label="Amplitude (μV)"
)

# Display and save
output_path = joinpath(@__DIR__, "erp_3d_topoplot.png")

save(output_path, fig)
display(fig)

println("3D topoplot saved to: ", output_path)
