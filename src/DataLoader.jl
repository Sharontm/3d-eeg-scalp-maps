"""
DataLoader.jl

Discovers and loads ERP CORE `.erp` files (EEGLAB/ERPLAB MATLAB structures)
that are actually present in `erp_data/`, and exposes their electrode
geometry, condition labels, and voltage data in plain Julia arrays.

Only datasets that are physically cached on disk are ever reported as
available -- nothing is hard-coded or fabricated. Run `down_erp_vscode.jl`
(with network access) to cache additional subjects/tasks; the dashboard
will pick them up automatically on next launch.
"""
module DataLoader

using MAT

export ERPDataset, discover_datasets, load_dataset, as_float,
       condition_labels, electrode_positions_3d, electrode_polar_2d

const ERP_DATA_DIR = joinpath(@__DIR__, "..", "erp_data")

"Known ERP CORE task identifiers (used only to validate file names)."
const KNOWN_TASKS = ("P3", "N2pc", "N170", "MMN")

"""
    as_float(x)

ERPLAB stores many scalar fields as 1x1 Matlab arrays. Convert whatever
MAT.jl hands back into a plain `Float64`, returning `NaN` for empty fields
(e.g. electrode positions on non-scalp channels such as EOG).
"""
function as_float(x)
    x isa Number && return Float64(x)
    v = vec(x)
    isempty(v) && return NaN
    return Float64(only(v))
end

"One fully loaded ERP CORE recording for a single subject/task."
struct ERPDataset
    task::String
    subject::Int
    file_path::String

    labels::Vector{String}          # scalp EEG channel labels only
    n_channels::Int

    x::Vector{Float64}              # cm, EEGLAB head coordinate system
    y::Vector{Float64}
    z::Vector{Float64}
    theta::Vector{Float64}          # EEGLAB 2-D polar angle (deg)
    radius::Vector{Float64}         # EEGLAB 2-D polar radius (head units)

    times::Vector{Float64}          # ms
    srate::Float64                  # Hz

    bindata::Array{Float64,3}       # (channel, time, condition)
    condition_names::Vector{String}
end

"""
    discover_datasets(; dir = ERP_DATA_DIR)

Scan `dir` for files named `erpcore_<subject>_<task>.erp` and return a
`Dict{String, Vector{Int}}` mapping each available task to its sorted,
available subject numbers. Only tasks/subjects with a cached file are
included -- this is how the dashboard decides which controls to enable.
"""
function discover_datasets(; dir = ERP_DATA_DIR)
    found = Dict{String,Vector{Int}}()
    isdir(dir) || return found

    for fname in readdir(dir)
        m = match(r"^erpcore_(\d+)_([A-Za-z0-9]+)\.erp$", fname)
        m === nothing && continue
        subject = parse(Int, m.captures[1])
        task = m.captures[2]
        task in KNOWN_TASKS || continue
        push!(get!(found, task, Int[]), subject)
    end

    for task in keys(found)
        sort!(found[task])
    end
    return found
end

"""
    load_dataset(task, subject; dir = ERP_DATA_DIR)

Load the cached `.erp` file for `task`/`subject` and return an
`ERPDataset`. Throws if the file is not present -- callers should check
`discover_datasets` first rather than relying on this to fail silently.
"""
function load_dataset(task::AbstractString, subject::Integer; dir = ERP_DATA_DIR)
    file_path = joinpath(dir, "erpcore_$(subject)_$(task).erp")
    isfile(file_path) || error(
        "No cached ERP file for task=$task, subject=$subject at $file_path. " *
        "Run down_erp_vscode.jl with network access to download it first.",
    )

    erp = MAT.matread(file_path)["ERP"]
    chanlocs = erp["chanlocs"]
    all_labels = String.(vec(chanlocs["labels"]))

    # Scalp EEG channels are exactly those with a real (non-NaN) scalp
    # position; ERP CORE appends EOG/derived channels with empty coords.
    n_total = length(all_labels)
    is_scalp = [!isnan(as_float(chanlocs["X"][i])) for i in 1:n_total]
    n_channels = count(is_scalp)
    scalp_idx = findall(is_scalp)

    labels = all_labels[scalp_idx]
    x = [as_float(chanlocs["X"][i]) for i in scalp_idx]
    y = [as_float(chanlocs["Y"][i]) for i in scalp_idx]
    z = [as_float(chanlocs["Z"][i]) for i in scalp_idx]
    theta = [as_float(chanlocs["theta"][i]) for i in scalp_idx]
    radius = [as_float(chanlocs["radius"][i]) for i in scalp_idx]

    times = Float64.(vec(erp["times"]))
    srate = Float64(erp["srate"])

    n_time = length(times)
    n_bin = Int(erp["nbin"])
    bindata = Array{Float64}(undef, n_channels, n_time, n_bin)
    for b in 1:n_bin
        bindata[:, :, b] = Float64.(erp["bindata"][scalp_idx, :, b])
    end

    bindescr = erp["bindescr"]
    condition_names = [strip(String(bindescr[i])) for i in 1:n_bin]

    return ERPDataset(
        String(task), Int(subject), file_path,
        labels, n_channels,
        x, y, z, theta, radius,
        times, srate,
        bindata, condition_names,
    )
end

"Return `(labels, [-?]condition_names)` -- convenience passthrough."
condition_labels(d::ERPDataset) = d.condition_names

"Normalized 3-D direction vectors `(ux, uy, uz)` for every scalp electrode."
function electrode_positions_3d(d::ERPDataset)
    n = d.n_channels
    ux = Vector{Float64}(undef, n)
    uy = Vector{Float64}(undef, n)
    uz = Vector{Float64}(undef, n)
    for i in 1:n
        r = sqrt(d.x[i]^2 + d.y[i]^2 + d.z[i]^2)
        ux[i] = d.x[i] / r
        uy[i] = d.y[i] / r
        uz[i] = d.z[i] / r
    end
    return ux, uy, uz
end

"2-D electrode positions `(px, py)` on the standard EEGLAB topoplot disc."
function electrode_polar_2d(d::ERPDataset)
    n = d.n_channels
    px = Vector{Float64}(undef, n)
    py = Vector{Float64}(undef, n)
    for i in 1:n
        t = deg2rad(d.theta[i])
        px[i] = d.radius[i] * sin(t)
        py[i] = d.radius[i] * cos(t)
    end
    return px, py
end

end # module
