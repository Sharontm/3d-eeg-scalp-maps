#=
Automatic geometric quality assurance for candidate EEG positions.
Julia only; no mouse picking, Python, or manual transformations.

NOT anatomical ground-truth validation: requires independent digitized electrodes
or anatomical fiducials to establish absolute placement accuracy.

Inputs (relative to this file):
  bem/electrodes_mapped.csv
  electrodes_on_sculpt_CANDIDATES.csv
  registration_scalp_refined.toml
  head_model/realistic_head.stl
Outputs:
  automatic_electrode_qa.csv
=#
module AutomaticElectrodeQA

using DelimitedFiles
using LinearAlgebra
using Statistics
using Printf
using TOML
using FileIO
using MeshIO
using GeometryBasics
using NearestNeighbors

const ROOT = @__DIR__

function read_electrodes(path)
    isfile(path) || error("Missing input: $path")
    data, hdr = readdlm(path, ',', Any, '\n'; header=true)
    size(data, 2) >= 6 || error("Expected at least 6 CSV columns in $path")
    names = uppercase.(strip.(string.(data[:, 1])))
    length(unique(names)) == length(names) || error("Duplicate channel names in $path")
    pts = Float64.(data[:, 2:4]) # N x 3, millimeters in fsaverage MRI RAS
    gaps = Float64.(data[:, 6])
    all(isfinite, pts) || error("Non-finite electrode coordinates in $path")
    all(isfinite, gaps) || error("Non-finite projection distances in $path")
    return Dict(names[i] => (p=vec(pts[i, :]), gap=gaps[i]) for i in eachindex(names))
end

function read_affine(path)
    isfile(path) || error("Missing registration: $path")
    params = TOML.parsefile(path)
    haskey(params, "affine_4x4_rows") || error("Expected affine_4x4_rows in $path")
    rows = params["affine_4x4_rows"]
    length(rows) == 4 && all(length(r) == 4 for r in rows) || error("Expected a 4x4 affine")
    A = [Float64(rows[i][j]) for i in 1:4, j in 1:4]
    all(isfinite, A) || error("Non-finite registration matrix")
    return A
end

function scalp_tree(mesh_path, A; max_vertices=250_000)
    isfile(mesh_path) || error("Missing realistic STL: $mesh_path")
    head = FileIO.load(mesh_path)
    verts = GeometryBasics.coordinates(head)
    n = length(verts)
    n > 0 || error("STL contains no vertices")
    step = max(1, cld(n, max_vertices))
    selected = 1:step:n
    M = Matrix{Float64}(undef, 3, length(selected))
    R = A[1:3, 1:3]
    t = A[1:3, 4]
    for (j, i) in enumerate(selected)
        p = verts[i]
        M[:, j] = R * Float64[p[1], p[2], p[3]] + t
    end
    println("Scalp-distance approximation: ", size(M, 2), " of ", n, " STL vertices")
    return KDTree(M)
end

function unique_reference_neighbours(reference, labels; k=3)
    pairs = Set{Tuple{String, String}}()
    for name in labels
        d = sort([(norm(reference[name].p - reference[other].p), other)
                  for other in labels if other != name]; by=first)
        for (_, other) in Iterators.take(d, k)
            push!(pairs, name < other ? (name, other) : (other, name))
        end
    end
    return sort(collect(pairs))
end

function run()
    ref_path = joinpath(ROOT, "bem", "electrodes_mapped.csv")
    candidate_path = joinpath(ROOT, "electrodes_on_sculpt_CANDIDATES.csv")
    registration_path = joinpath(ROOT, "registration_scalp_refined.toml")
    sculpt_path = joinpath(ROOT, "head_model", "realistic_head.stl")

    ref = read_electrodes(ref_path)
    cand = read_electrodes(candidate_path)
    names = sort(collect(keys(ref)))
    Set(names) == Set(keys(cand)) || error("Reference and candidate channel labels differ")
    length(names) == 28 || @warn "Expected 28 EEG channels, found $(length(names))"

    A = read_affine(registration_path)
    S = A[1:3, 1:3]
    sv = svdvals(S)
    scale_spread = maximum(sv) / minimum(sv) - 1.0
    det(S) > 0 || @warn "Registration may contain a reflection!"

    tree = scalp_tree(sculpt_path, A)

    # Retrospective QA of projection from fsaverage to the realistic head.
    # The source CSV from the earlier pipeline contains display offsets;
    # numerical distances below are therefore approximate QA diagnostics.
    displacement = Dict(name => norm(cand[name].p - ref[name].p) for name in names)
    mesh_gap = Dict{String, Float64}()
    for name in names
        _, nearest_dist = nn(tree, cand[name].p)
        mesh_gap[name] = nearest_dist
    end

    # Compare local montage distances after transfer. The median ratio
    # allows for uniform change in head size; outliers suggest distortion.
    pairs = unique_reference_neighbours(ref, names)
    ratios = Dict(pair => norm(cand[pair[1]].p - cand[pair[2]].p) /
                          max(norm(ref[pair[1]].p - ref[pair[2]].p), eps())
                  for pair in pairs)
    global_size_ratio = median(collect(values(ratios)))
    worst_local = Dict(name => 0.0 for name in names)
    for (pair, ratio) in ratios
        deviation = abs(ratio / global_size_ratio - 1.0)
        for name in pair
            worst_local[name] = max(worst_local[name], deviation)
        end
    end

    # Basic expected EEG ordering in MRI RAS: +X right, +Y anterior, +Z up.
    region_checks = Pair{String, Bool}[]
    function check(msg, condition)
        push!(region_checks, msg => condition)
    end
    p(n) = cand[n].p
    for (left, right) in (("FP1", "FP2"), ("C3", "C4"), ("O1", "O2"))
        if haskey(cand, left) && haskey(cand, right)
            check("$left is left of $right", p(left)[1] < p(right)[1])
        end
    end
    for (front, back) in (("FP1", "FZ"), ("FZ", "CZ"), ("CZ", "PZ"), ("PZ", "O1"))
        if haskey(cand, front) && haskey(cand, back)
            check("$front is anterior to $back", p(front)[2] > p(back)[2])
        end
    end
    if all(haskey(cand, n) for n in ("CZ", "FZ", "PZ"))
        check("CZ higher than FZ and PZ", p("CZ")[3] > max(p("FZ")[3], p("PZ")[3]))
    end

    # Exploratory, conservative flags — NOT validated clinical tolerances.
    # Note: vertex sampling, mesh resolution and previous marker display offsets
    # influence these values. Treat individual flags as inspection prompts.
    output = joinpath(ROOT, "automatic_electrode_qa.csv")
    flagged = String[]
    open(output, "w") do io
        println(io, "label,prior_projection_gap_mm,candidate_mesh_vertex_gap_mm,transfer_displacement_mm,max_local_spacing_deviation_pct,flags")
        for name in names
            issues = String[]
            cand[name].gap > 8.0 && push!(issues, "PRIOR_GAP_GT_8MM")
            mesh_gap[name] > 8.0 && push!(issues, "SURFACE_GAP_GT_8MM")
            displacement[name] > 15.0 && push!(issues, "TRANSFER_GT_15MM")
            worst_local[name] > 0.25 && push!(issues, "LOCAL_SPACING_GT_25PCT")
            !isempty(issues) && push!(flagged, name)
            @printf(io, "%s,%.3f,%.3f,%.3f,%.2f,%s\n",
                    name, cand[name].gap, mesh_gap[name], displacement[name],
                    100 * worst_local[name], isempty(issues) ? "NO_HEURISTIC_FLAG" : join(issues, "|"))
        end
    end

    println("\n=== AUTOMATIC EEG GEOMETRY QA (NOT ANATOMICAL GROUND TRUTH) ===")
    println("Channels: ", length(names))
    @printf("Initial candidate projection gap (reported): median %.2f mm, maximum %.2f mm\n",
            median([cand[n].gap for n in names]), maximum([cand[n].gap for n in names]))
    @printf("Candidate-to-STL vertex gap (sampled): median %.2f mm, maximum %.2f mm\n",
            median(collect(values(mesh_gap))), maximum(collect(values(mesh_gap))))
    @printf("Reference-to-sculpt coordinate displacement: median %.2f mm, maximum %.2f mm\n",
            median(collect(values(displacement))), maximum(collect(values(displacement))))
    @printf("Local montage spacing median scale factor: %.3f\n", global_size_ratio)
    @printf("Uniformity of saved registration scale (singular value spread): %.3f%%\n", 100 * scale_spread)
    println("\nCoordinate region checks:")
    for (msg, pass) in region_checks
        println(pass ? "  PASS  " : "  REVIEW  ", msg)
    end
    println("\nChannels flagged for inspection: ", isempty(flagged) ? "none" : join(flagged, ", "))
    println("Per-electrode report: ", output)
    println("\nLIMITATION: all tests are geometric consistency diagnostics, not independent anatomical validation.")
    println("Exact electrode accuracy requires measured sites or independently established anatomical landmarks.")
end

run()
end # module
