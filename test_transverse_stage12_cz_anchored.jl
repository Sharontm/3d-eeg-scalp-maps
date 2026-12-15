module Stage12CzAnchored
using LinearAlgebra, Statistics, DelimitedFiles, Printf
include(joinpath(@__DIR__, "test_transverse_1020_stage11.jl"))
const S = Stage11Transverse
const B = S.B
const ROOT = @__DIR__
const LABELS = ("C3", "CZ", "C4")

# Reuses the Stage-11 path construction; changes only electrode sampling.
# Full LPA -> Cz -> RPA arc 10–20 fractions are 30%, 50%, 70%.
# In a split, Cz-centered arc they become:
#   C3 = 60% of LPA -> Cz,  C4 = 40% of Cz -> RPA.
# The Stage-11 'CZ' sampled at 50% is diagnostic, NOT the forced crossing.
function infer_cz_anchored(W, F, fid)
    old = S.infer_transverse(W, F, fid)
    route = old.path
    length(route) >= 3 || error("Transverse route is too short")

    # Stage 11's route was explicitly constructed through the mesh vertex
    # nearest the independently estimated sagittal Cz.
    deltas = [norm(W[:,v] - old.cz_midline) for v in route]
    k = argmin(deltas)
    (1 < k < length(route)) || error("Cz waypoint at transverse endpoint")

    left  = route[1:k]    # LPA -> snapped Cz
    right = route[k:end]  # snapped Cz -> RPA
    left_length  = sum(norm(W[:,left[j+1]]-W[:,left[j]]) for j in 1:(length(left)-1))
    right_length = sum(norm(W[:,right[j+1]]-W[:,right[j]]) for j in 1:(length(right)-1))

    p = Dict{String,Vector{Float64}}(
        "C3" => B.at_fraction(W, left, 0.60),
        "CZ" => copy(old.cz_midline),  # independent sagittal estimate
        "C4" => B.at_fraction(W, right, 0.40),
    )
    ordering = p["C3"][1] < p["CZ"][1] < p["C4"][1]
    snap_gap = norm(W[:,route[k]] - old.cz_midline)
    return (positions=p, ordering_ok=ordering, left_length=left_length,
            right_length=right_length, full_arc=left_length+right_length,
            cz_fraction=left_length/(left_length+right_length),
            snapped_cz_gap=snap_gap,
            old_midpoint_offset=old.cz_midpoint_offset,
            old=old)
end

function run()
    V,F=B.read_obj(joinpath(ROOT,"bem","scalp_mesh.obj"))
    fid=B.read_fiducials(joinpath(ROOT,"bem","fsaverage-fiducials.fif"))
    raw,_=readdlm(joinpath(ROOT,"bem","electrodes_mapped.csv"), ',', Any, '\n';header=true)
    names=uppercase.(strip.(string.(raw[:,1])))
    ref=Dict(names[i]=>Float64.(vec(raw[i,2:4])) for i in eachindex(names))
    all(haskey(ref,label) for label in LABELS) || error("Missing C3/CZ/C4 reference electrodes")

    # Ground-truth synthetic warps deliberately separate from inference.
    center=vec(mean(V;dims=2))
    base=infer_cz_anchored(V,F,fid)
    @printf("\n=== STAGE 12: Cz-ANCHORED LATERAL PLACEMENT ===\n")
    @printf("Original transverse crossing: Cz at %.2f%% of path, not exactly 50%%\n",100*base.cz_fraction)
    @printf("Stage-11 midpoint mismatch %.2f mm; true snapped waypoint gap %.2f mm\n",
            base.old_midpoint_offset,base.snapped_cz_gap)
    @printf("Reference montage comparisons (evaluation only):\n")
    for label in LABELS
        @printf("  %-2s Stage11 %.2f mm  |  anchored %.2f mm\n",label,
                norm(base.old.positions[label]-ref[label]),
                norm(base.positions[label]-ref[label]))
    end

    println("\nSynthetic errors against WARPED SAME-METHOD original candidates:")
    println("(This measures consistency, not genuine anatomical localization.)")
    output=joinpath(ROOT,"stage12_cz_anchored_results.csv")
    open(output,"w") do io
        println(io,"scenario,method,label,pred_x_mm,pred_y_mm,pred_z_mm,truth_x_mm,truth_y_mm,truth_z_mm,error_mm,arc_mm,cz_fraction,cz_midpoint_mismatch_mm,cz_snap_gap_mm,ordering_ok")
        for scenario in S.CASES
            W=S.warp_mesh(V,center,scenario)
            targetfid=Dict(k=>S.warp(fid[k],center,scenario) for k in ("NAS","LPA","RPA"))
            result=infer_cz_anchored(W,F,targetfid)
            old_err=Float64[]
            new_err=Float64[]
            for (method, prediction, baseline, errors) in
                (("stage11",result.old.positions,base.old.positions,old_err),
                 ("cz_anchored",result.positions,base.positions,new_err))
                for label in LABELS
                    expected=S.warp(baseline[label],center,scenario)
                    predicted=prediction[label]
                    err=norm(predicted-expected)
                    push!(errors,err)
                    @printf(io,"%s,%s,%s,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%s\n",
                            scenario,method,label,predicted...,expected...,err,result.full_arc,
                            result.cz_fraction,result.old_midpoint_offset,result.snapped_cz_gap,
                            string(result.ordering_ok))
                end
            end
            @printf("%-19s Stage11 med/max %.2f / %.2f mm | Cz-anchored med/max %.2f / %.2f mm | ordering %s\n",
                    scenario,median(old_err),maximum(old_err),median(new_err),maximum(new_err),
                    result.ordering_ok ? "PASS" : "CHECK")
            @printf("                     Cz waypoint fraction %.2f%% | midpoint mismatch %.2f mm | snap gap %.2f mm\n",
                    100*result.cz_fraction,result.old_midpoint_offset,result.snapped_cz_gap)
        end
    end
    println("Saved: ",output)
    println("Important: 0 mm Cz-centered mismatch is imposed by construction, not independent agreement of two measurements.")
    println("This benchmark tests synthetic stability; landmarks remain metadata and inion remains a geometric proxy.")
end

run()
end # module Stage12CzAnchored
