import csv
from pathlib import Path

import mne
import numpy as np
from scipy.io import loadmat
from scipy.spatial import cKDTree
from mne.io.constants import FIFF

# ====================================================
# 1. FILE PATHS
# ====================================================

project_dir = Path(__file__).resolve().parent

erp_path = project_dir / "erp_data" / "erpcore_10_P3.erp"

scalp_path = project_dir / "bem" / "outer_skin.surf"

trans_path = project_dir / "bem" / "fsaverage-trans.fif"

obj_path = project_dir / "bem" / "scalp_mesh.obj"

csv_path = project_dir / "bem" / "electrodes_mapped.csv"

# ====================================================
# 2. LOAD ERP CORE DATA
# ====================================================

erp = loadmat(
    erp_path,
    struct_as_record=False,
    squeeze_me=True
)["ERP"]

# Select the 28 scalp EEG channels
channels = np.ravel(erp.chanlocs)[:28]

labels = [str(ch.labels).strip() for ch in channels]

# Select voltage values at approximately 300 ms
times = np.asarray(erp.times).ravel()

time_index = np.argmin(np.abs(times - 300))

voltages = np.asarray(erp.bindata)[
    :28, time_index, 0
]

print("EEG channels:", len(labels))
print("Selected time:", times[time_index], "ms")

# ====================================================
# 3. LOAD ANATOMICAL SCALP MESH
# ====================================================

vertices, faces = mne.read_surface(scalp_path)

# FreeSurfer surface coordinates are in millimeters.
# MNE transformations operate in meters.
vertices_m = vertices / 1000.0

print("Scalp vertices:", len(vertices))
print("Scalp faces:", len(faces))

# Export an OBJ file for Julia
with open(obj_path, "w") as f:

    for x, y, z in vertices:
        f.write(f"v {x} {y} {z}\n")

    for a, b, c in faces:
        f.write(f"f {a+1} {b+1} {c+1}\n")

print("Saved:", obj_path)

# ====================================================
# 4. GET STANDARD ELECTRODE POSITIONS
# ====================================================

montage = mne.channels.make_standard_montage(
    "standard_1005"
)

# Compute the transformation to MNE head coordinates
native_to_head = mne.channels.compute_native_head_t(montage)

# Apply the transformation to the electrode positions
montage.apply_trans(native_to_head)

positions = {
    name.upper(): position
    for name, position
    in montage.get_positions()["ch_pos"].items()
}

missing = [
    label for label in labels
    if label.upper() not in positions
]

if missing:
    raise ValueError(
        f"Electrodes missing from montage: {missing}"
    )

electrodes_head = np.array([
    positions[label.upper()]
    for label in labels
])

# ====================================================
# 5. TRANSFORM ELECTRODES INTO MRI COORDINATES
# ====================================================

trans = mne.read_trans(trans_path)

# Ensure the transformation goes from head to MRI
if (
    trans["from"] == FIFF.FIFFV_COORD_HEAD
    and trans["to"] == FIFF.FIFFV_COORD_MRI
):
    transform_matrix = trans["trans"]

elif (
    trans["from"] == FIFF.FIFFV_COORD_MRI
    and trans["to"] == FIFF.FIFFV_COORD_HEAD
):
    transform_matrix = np.linalg.inv(trans["trans"])

else:
    raise ValueError("Unexpected transformation coordinates")

electrodes_mri = mne.transforms.apply_trans(
    transform_matrix,
    electrodes_head
)

# ====================================================
# 6. PROJECT ELECTRODES ONTO THE SCALP
# ====================================================

# Find the nearest scalp vertex for each electrode
tree = cKDTree(vertices_m)

distances, nearest_indices = tree.query(
    electrodes_mri
)

projected = vertices_m[nearest_indices]

# Move markers 2 mm outward for visibility
center = np.median(vertices_m, axis=0)

directions = projected - center

directions /= np.maximum(
    np.linalg.norm(directions, axis=1, keepdims=True),
    1e-9
)

visible_positions = projected + 0.002 * directions

# ====================================================
# 7. SAVE RESULTS FOR JULIA
# ====================================================

with open(csv_path, "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "label",
        "x_mm",
        "y_mm",
        "z_mm",
        "voltage_uv",
        "projection_distance_mm"
    ])

    for i, label in enumerate(labels):

        x, y, z = visible_positions[i] * 1000

        writer.writerow([
            label,
            x,
            y,
            z,
            float(voltages[i]),
            float(distances[i] * 1000)
        ])

print("Saved:", csv_path)

print(
    "Median projection distance:",
    round(np.median(distances) * 1000, 2),
    "mm"
)

print(
    "Maximum projection distance:",
    round(np.max(distances) * 1000, 2),
    "mm"
)

if np.max(distances) > 0.015:
    print(
        "WARNING: Some electrodes are more than "
        "15 mm from the scalp before projection. "
        "Review the alignment carefully."
    )

print("Electrode mapping completed!")