# Dashboard handoff: read and verify Phase C18 montage exports.
# Uses Julia standard libraries plus GeometryBasics (already in the EEG project).
# Usage:
#   include("dashboard_montage_loader.jl")
#   data = DashboardMontageLoader.load_montage("B7")  # or "C16"
#   data.labels, data.xyz_mm, data.coordinate_frame
#   points = DashboardMontageLoader.points_for_makie(data)  # GeometryBasics optional
#
# This loader does not infer EEG anatomical accuracy or change coordinates.
module DashboardMontageLoader
using TOML, LinearAlgebra, Printf
using GeometryBasics: Point3f
export load_montage, points_for_makie, check_handoff

const ROOT = @__DIR__
const EXPORT_DIR = joinpath(ROOT, "phaseC18_exports")
const EXPECTED_FRAME = "registered_realistic_stl_mm"

function csvrows(path::AbstractString)
    isfile(path) || error("Missing C18 export: $path. Run phaseC18_final_integration.jl first.")
    lines = filter(s -> !isempty(strip(s)), readlines(path))
    isempty(lines) && error("Empty CSV: $path")
    columns = lowercase.(strip.(split(first(lines), ',')))
    rows = [strip.(split(line, ',')) for line in lines[2:end]]
    all(length(row) == length(columns) for row in rows) || error("CSV row length mismatch: $path")
    return columns, rows
end

function coordinates(path)
    columns, rows = csvrows(path)
    columns == ["label", "x_mm", "y_mm", "z_mm"] || error("Unexpected electrode CSV header in $path: $(join(columns, ','))")
    labels = String[]
    xyz = Matrix{Float64}(undef, 3, length(rows))
    for (j, row) in enumerate(rows)
        label = uppercase(strip(row[1]))
        isempty(label) && error("Empty label on row $(j+1) of $path")
        push!(labels, label)
        for k in 1:3
            xyz[k,j] = parse(Float64, row[k+1])
            isfinite(xyz[k,j]) || error("Non-finite coordinate at $label in $path")
        end
    end
    length(unique(labels)) == length(labels) || error("Duplicate channel labels in $path")
    return labels, xyz
end

"""Load exactly one of the exported B7 or C16 montages; no implicit selection."""
function load_montage(variant::AbstractString; export_dir::AbstractString=EXPORT_DIR)
    v = uppercase(strip(variant))
    v in ("B7", "C16") || error("Choose variant=\"B7\" or \"C16\" explicitly")
    manifest_path = joinpath(export_dir, "montage_manifest.toml")
    isfile(manifest_path) || error("Missing manifest: $manifest_path")
    meta = TOML.parsefile(manifest_path)
    get(meta, "coordinate_frame", nothing) == EXPECTED_FRAME || error("Unexpected coordinate frame in manifest")
    get(meta, "units", nothing) == "mm" || error("Expected coordinates in millimetres")
    get(meta, "anatomical_validation", nothing) == "NOT_PERFORMED" || error("Unexpected validation status; review manifest")
    paths = get(meta, "exports", nothing)
    paths isa AbstractDict || error("Manifest missing exports table")
    filename = get(paths, v, nothing)
    filename isa AbstractString || error("Manifest missing $v file")
    labels, xyz = coordinates(joinpath(export_dir, filename))
    expected_labels = uppercase.(string.(meta["channel_labels"]))
    length(labels) == Int(meta["channel_count"]) == 28 || error("Expected exactly 28 channel positions")
    labels == expected_labels || error("Electrode labels/order do not match manifest")
    return (variant=v, labels=labels, xyz_mm=xyz, coordinate_frame=EXPECTED_FRAME,
            units="mm", validation_status="EXPERIMENTAL_UNVERIFIED",
            source_file=joinpath(export_dir, filename))
end

"""Convert Nx3 coordinates to GeometryBasics Point3f for Makie plotting."""
function points_for_makie(data)
    return [Point3f(data.xyz_mm[1,i], data.xyz_mm[2,i], data.xyz_mm[3,i])
            for i in eachindex(data.labels)]
end

"""Validate the two C18 exports, comparison displacements and basic geometry."""
function check_handoff(; export_dir::AbstractString=EXPORT_DIR)
    b = load_montage("B7"; export_dir=export_dir)
    c = load_montage("C16"; export_dir=export_dir)
    b.labels == c.labels || error("Channel labels differ between B7 and C16")
    shifts = [norm(c.xyz_mm[:,i] - b.xyz_mm[:,i]) for i in eachindex(b.labels)]
    columns, rows = csvrows(joinpath(export_dir, "B7_C16_28_comparison.csv"))
    idx = findfirst(==("c16_minus_b7_mm"), columns)
    label_idx = findfirst(==("label"), columns)
    idx === nothing && error("Comparison CSV missing displacement column")
    label_idx === nothing && error("Comparison CSV missing label column")
    length(rows) == 28 || error("Comparison CSV must have 28 rows")
    for (i,row) in enumerate(rows)
        uppercase(row[label_idx]) == b.labels[i] || error("Comparison label mismatch at row $i")
        abs(parse(Float64,row[idx]) - shifts[i]) <= 2e-5 || error("Displacement mismatch for $(b.labels[i])")
    end
    println("=== PHASE C18 DASHBOARD HANDOFF CHECK ===")
    println("B7 labels:  $(length(b.labels)) / 28  PASS")
    println("C16 labels: $(length(c.labels)) / 28  PASS")
    println("Coordinate frame: $(b.coordinate_frame) | units: mm")
    @printf("B7 -> C16 median/max movement: %.2f / %.2f mm\n", median_sort(shifts), maximum(shifts))
    println("Comparison CSV consistency: PASS")
    println("Anatomical validation: NOT PERFORMED")
    println("Ready for data-format handoff; requires matching head transform in the dashboard.")
    return (b7=b, c16=c, shifts_mm=shifts)
end

function median_sort(xs)
    sorted=sort(copy(xs)); n=length(sorted)
    isodd(n) ? sorted[(n+1)÷2] : (sorted[n÷2]+sorted[n÷2+1])/2
end
end

# Execute the handoff check when included. Access the datasets via
# DashboardMontageLoader.load_montage("B7") or ("C16") afterwards.
Base.invokelatest(DashboardMontageLoader.check_handoff)
