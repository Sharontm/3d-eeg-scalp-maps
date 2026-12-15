module Stage14FrontoParietalEndpoints
using LinearAlgebra, Statistics, DelimitedFiles, Printf
using NearestNeighbors
include(joinpath(@__DIR__, "test_frontoparietal_stage13.jl"))
const S13 = Stage13FrontoParietal
const S11 = S13.S
const B = S13.B
const ROOT = @__DIR__
const MODES = ("low_stage13", "fractional35", "fractional55")
const LABELS = ("F3", "F4", "P3", "P4")

# Scan the same mesh vertices and side/Y constraints as Stage 13, but
# select a different PRESPECIFIED vertical target (no reference montage).
function endpoint_index(W, fid, anchor, side, scale, mode)
    ear = fid[side == :left ? "LPA" : "RPA"]
    cx = (fid["LPA"][1] + fid["RPA"][1]) / 2
    halfwidth = abs(fid["RPA"][1] - fid["LPA"][1]) / 2
    targetx = cx + (side == :left ? -1.0 : 1.0)*0.90*halfwidth
    targetz = if mode == "low_stage13"
        ear[3] + 8.0*scale
    elseif mode == "fractional35"
        ear[3] + 0.35*(anchor[3] - ear[3])
    elseif mode == "fractional55"
        ear[3] + 0.55*(anchor[3] - ear[3])
    else
        error("Unknown endpoint mode: $mode")
    end
    cy = anchor[2]
    candidates = findall(i -> abs(W[2,i]-cy)<18.0*scale &&
        (side == :left ? W[1,i]<cx-0.45*halfwidth : W[1,i]>cx+0.45*halfwidth),
        axes(W,2))
    isempty(candidates) && error("No lateral candidates on $(side) at y=$cy")
    # Normalized search objective, SAME weights as Stage 13.
    score(i) = ((W[1,i]-targetx)/20.0)^2 +
               ((W[2,i]-cy)/9.0)^2 +
               ((W[3,i]-targetz)/25.0)^2
    return candidates[argmin(score.(candidates))]
end

# Prediction inputs contain ONLY target head mesh plus three anatomical
# landmarks (NAS/LPA/RPA) and a declared geometric endpoint strategy.
function predict(W,F,fid,mode)
    G = B.edge_graph(W,F)
    tree = KDTree(W)
    anchors,scale = S13.midline_sites(W,F,fid,G,tree)
    positions = Dict{String,Vector{Float64}}()
    details = Dict{String,NamedTuple}()
    for (band,midlabel,lname,rname) in (("frontal","FZ","F3","F4"),
                                        ("parietal","PZ","P3","P4"))
        anchor = anchors[midlabel]
        l = endpoint_index(W,fid,anchor,:left,scale,mode)
        r = endpoint_index(W,fid,anchor,:right,scale,mode)
        snap = knn(tree,anchor,1,true)[1][1]
        pseudo = Dict("LPA"=>copy(W[:,l]),"RPA"=>copy(W[:,r]))
        leftpath,llen = S11.transverse_shortest_path(G,l,snap,W,pseudo,anchor;
                                                     lambda=5.0,bandwidth=20*scale)
        rightpath,rlen = S11.transverse_shortest_path(G,snap,r,W,pseudo,anchor;
                                                      lambda=5.0,bandwidth=20*scale)
        positions[lname] = B.at_fraction(W,leftpath,0.60)
        positions[rname] = B.at_fraction(W,rightpath,0.40)
        details[band] = (length_mm=llen+rlen,
                         crossing_fraction=llen/(llen+rlen),
                         anchor_snap_mm=norm(W[:,snap]-anchor),
                         left_endpoint=copy(W[:,l]),
                         right_endpoint=copy(W[:,r]),
                         endpoint_height_left=W[3,l],
                         endpoint_height_right=W[3,r],
                         ordering=positions[lname][1]<anchor[1]<positions[rname][1])
    end
    return (positions=positions,details=details,anchors=anchors)
end

function run()
    V,F=B.read_obj(joinpath(ROOT,"bem","scalp_mesh.obj"))
    fid=B.read_fiducials(joinpath(ROOT,"bem","fsaverage-fiducials.fif"))
    center=vec(mean(V;dims=2))
    raw,_=readdlm(joinpath(ROOT,"bem","electrodes_mapped.csv"),',',Any,'\n';header=true)
    names=uppercase.(strip.(string.(raw[:,1])))
    reference=Dict(names[i]=>Float64.(vec(raw[i,2:4])) for i in eachindex(names))
    baseline=Dict(mode=>predict(V,F,fid,mode) for mode in MODES)
    println("\n=== STAGE 14: FRONTAL/PARIETAL ENDPOINT-SENSITIVITY BENCHMARK ===")
    println("All modes are prespecified. Montage is used ONLY to evaluate, not choose endpoints.")
    println("Endpoint proxies are NOT anatomical fiducials. All metrics are in mm.")
    println("\nREFERENCE HEAD: endpoint heights and montage agreement")
    for mode in MODES
        base=baseline[mode]
        println("Mode: ",mode)
        for band in ("frontal","parietal")
            d=base.details[band]
            @printf("  %-9s left/right endpoint z = %7.2f / %7.2f | arc = %7.2f | ordering %s\n",
                    band,d.endpoint_height_left,d.endpoint_height_right,d.length_mm,
                    d.ordering ? "PASS" : "CHECK")
        end
        for label in LABELS
            p=base.positions[label]
            if haskey(reference,label)
                @printf("  %-2s (%.2f, %.2f, %.2f) | montage difference %.2f\n",
                        label,p...,norm(p-reference[label]))
            else
                @printf("  %-2s (%.2f, %.2f, %.2f) | no montage reference\n",label,p...)
            end
        end
    end
    output=joinpath(ROOT,"stage14_endpoint_sensitivity_results.csv")
    open(output,"w") do io
        println(io,"mode,scenario,label,pred_x_mm,pred_y_mm,pred_z_mm,warped_same_mode_x_mm,warped_same_mode_y_mm,warped_same_mode_z_mm,stability_error_mm,original_montage_difference_mm,arc_mm,crossing_fraction,anchor_snap_mm,left_endpoint_z_mm,right_endpoint_z_mm,ordering_ok")
        println("\nSYNTHETIC SHAPE-ADAPTATION: errors vs WARPED SAME-MODE baseline candidates")
        for scenario in S11.CASES
            W=S11.warp_mesh(V,center,scenario)
            tfid=Dict(k=>S11.warp(fid[k],center,scenario) for k in ("NAS","LPA","RPA"))
            for mode in MODES
                result=predict(W,F,tfid,mode)
                base=baseline[mode]
                errors=Float64[]
                for label in LABELS
                    band=startswith(label,"F") ? "frontal" : "parietal"
                    d=result.details[band]
                    predicted=result.positions[label]
                    expected=S11.warp(base.positions[label],center,scenario)
                    err=norm(predicted-expected)
                    push!(errors,err)
                    refgap=haskey(reference,label) ? norm(base.positions[label]-reference[label]) : NaN
                    @printf(io,"%s,%s,%s,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%s\n",
                            mode,scenario,label,predicted...,expected...,err,refgap,
                            d.length_mm,d.crossing_fraction,d.anchor_snap_mm,
                            d.endpoint_height_left,d.endpoint_height_right,string(d.ordering))
                end
                @printf("%-19s %-13s median/max %.2f / %.2f | ordering %s\n",
                        scenario,mode,median(errors),maximum(errors),
                        all(d.ordering for d in values(result.details)) ? "PASS" : "CHECK")
            end
        end
    end
    println("\nSaved: ",output)
    println("Stage 13 low_stage13 should reproduce Stage 13 results (within rounding).")
    println("Do not select a mode solely by lowest template score: these are proxy hypotheses, not clinical ground truth.")
    println("For new human heads, NAS/LPA/RPA and posterior landmarks still need anatomical validation.")
end

run()
end # module Stage14FrontoParietalEndpoints
