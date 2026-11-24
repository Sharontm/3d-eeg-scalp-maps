using GLMakie
using FileIO
using MeshIO
using DelimitedFiles
using GeometryBasics

# Open an interactive GLMakie window
GLMakie.activate!(inline=false)

# =====================================================
# STEP 1: LOAD THE ANATOMICAL SCALP MESH
# =====================================================

mesh_path = joinpath(
    @__DIR__,
    "bem",
    "scalp_mesh.obj"
)

# Check that the mesh file exists
if !isfile(mesh_path)
    error("Scalp mesh not found: $mesh_path")
end

# Load the anatomical mesh
scalp_mesh = FileIO.load(mesh_path)

println("Anatomical scalp mesh loaded successfully!")

# =====================================================
# STEP 2: LOAD MAPPED EEG ELECTRODES
# =====================================================

csv_path = joinpath(
    @__DIR__,
    "bem",
    "electrodes_mapped.csv"
)

if !isfile(csv_path)
    error("Electrode CSV file not found: $csv_path")
end

# Read electrode information
data, header = readdlm(
    csv_path,
    ',',
    Any,
    '\n';
    header=true
)

# Extract electrode names
labels = string.(data[:, 1])

# Extract 3D electrode coordinates
x = Float32.(data[:, 2])
y = Float32.(data[:, 3])
z = Float32.(data[:, 4])

# Extract measured EEG voltages
voltages = Float32.(data[:, 5])

# Extract projection distances
distances = Float32.(data[:, 6])

println("Number of EEG electrodes: ", length(labels))

println(
    "Maximum projection distance: ",
    maximum(distances),
    " mm"
)

# =====================================================
# STEP 3: CREATE THE 3D FIGURE
# =====================================================

fig = Figure(size=(1100, 850))

ax = Axis3(
    fig[1, 1],

    title="3D EEG Electrode Mapping - fsaverage",

    aspect=:data,
    viewmode=:fit,

    azimuth=pi/2,
    elevation=0.2
)

# =====================================================
# STEP 4: DISPLAY ANATOMICAL HEAD
# =====================================================

mesh!(
    ax,
    scalp_mesh,

    color=RGBf(0.82, 0.84, 0.88),

    shading=true
)

# =====================================================
# STEP 5: DISPLAY EEG ELECTRODES
# =====================================================

electrode_plot = scatter!(
    ax,

    x, y, z,

    color=voltages,

    colormap=:viridis,

    colorrange=extrema(voltages),

    markersize=17,

    strokecolor=:black,

    strokewidth=1
)

# =====================================================
# STEP 6: ADD IMPORTANT ELECTRODE LABELS
# =====================================================

important_labels = Set([
    "FP1",
    "FP2",
    "FZ",
    "CZ",
    "PZ",
    "C3",
    "C4",
    "O1",
    "O2"
])

for i in eachindex(labels)

    if uppercase(labels[i]) in important_labels

        text!(
            ax,

            [Point3f(x[i], y[i], z[i])],

            text=[labels[i]],

            fontsize=13,

            color=:black,

            align=(:center, :bottom)
        )

    end

end

# =====================================================
# STEP 7: ADD COLORBAR
# =====================================================

Colorbar(
    fig[1, 2],

    electrode_plot,

    label="Amplitude (μV)"
)

# Hide coordinate axes
hidedecorations!(ax)
hidespines!(ax)

# =====================================================
# STEP 8: CREATE INTERACTIVE VIEW BUTTONS
# =====================================================

controls = fig[2, 1] = GridLayout()

# Front view button
front_btn = controls[1, 1] = Button(
    fig,
    label="Front"
)

# Back view button
back_btn = controls[1, 2] = Button(
    fig,
    label="Back"
)

# Left view button
left_btn = controls[1, 3] = Button(
    fig,
    label="Left"
)

# Right view button
right_btn = controls[1, 4] = Button(
    fig,
    label="Right"
)

# Top view button
top_btn = controls[1, 5] = Button(
    fig,
    label="Top"
)

# =====================================================
# STEP 9: DEFINE BUTTON FUNCTIONALITIES
# =====================================================

# Front
on(front_btn.clicks) do _

    ax.azimuth[] = pi/2
    ax.elevation[] = 0.2

end

# Back
on(back_btn.clicks) do _

    ax.azimuth[] = -pi/2
    ax.elevation[] = 0.2

end

# Left
on(left_btn.clicks) do _

    ax.azimuth[] = pi
    ax.elevation[] = 0.2

end

# Right
on(right_btn.clicks) do _

    ax.azimuth[] = 0.0
    ax.elevation[] = 0.2

end

# Top
on(top_btn.clicks) do _

    ax.azimuth[] = pi/2
    ax.elevation[] = pi/2 - 0.01

end

# =====================================================
# STEP 10: ADD ROTATION BUTTONS
# =====================================================

rotate_left_btn = controls[2, 2] = Button(
    fig,
    label="Rotate Left"
)

rotate_right_btn = controls[2, 4] = Button(
    fig,
    label="Rotate Right"
)

# Rotate left by 15 degrees
on(rotate_left_btn.clicks) do _

    ax.azimuth[] -= pi/12

end

# Rotate right by 15 degrees
on(rotate_right_btn.clicks) do _

    ax.azimuth[] += pi/12

end

# =====================================================
# STEP 11: DISPLAY INTERACTIVE VISUALIZATION
# =====================================================

display(GLMakie.Screen(), fig)

println("Interactive anatomical EEG visualization ready!")