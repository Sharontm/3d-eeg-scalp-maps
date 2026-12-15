module Stage13FrontoParietal
using LinearAlgebra, Statistics, DelimitedFiles, Printf
using NearestNeighbors
include(joinpath(@__DIR__, "test_transverse_1020_stage11.jl"))
const S = Stage11Transverse
const B = S.B
const ROOT = @__DIR__
const CASES = S.CASES
const LABELS = ("F3", "F4", "P3", "P4")

# Use the same scale-aware midline algorithm as Stage 11. No montage inputs.
function midline_sites(W,F,fid,G,tree)
    near(p) = knn(tree,p,1,true)[1][1]
    crown,inion,s,cx = S.scale_aware_anchors(W,fid)
    nas=near(fid["NAS"])
    p1,_=B.shortest_path(G,nas,crown,W,cx;lambda=15.0,width_mm=15*s)
    p2,_=B.shortest_path(G,crown,inion,W,cx;lambda=15.0,width_mm=15*s)
    path=vcat(p1,p2[2:end])
    return Dict("FZ"=>B.at_fraction(W,path,0.30),
                "PZ"=>B.at_fraction(W,path,0.70)),s
end

# Select a surface point near the side of the head, approximately at the
# anterior/posterior level of Fz/Pz, close to the fiducial height.
# This is a geometric ENDPOINT PROXY, not a standardized landmark.
# We use a target coordinate + weighted nearest-surface search; the y-location
# is intentionally stronger than x/z to prevent a path across the wrong band.
function endpoint_proxy(W, fid, anchor, side, scale)
    key=side==:left ? "LPA" : "RPA"
    ear=fid[key]
    cy=anchor[2]
    halfwidth=abs(fid["RPA"][1]-fid["LPA"][1])/2
    cx=(fid["LPA"][1]+fid["RPA"][1])/2
    targetx=cx+(side==:left ? -1 : 1)*0.90*halfwidth
    targetz=ear[3] + 8.0*scale
    # Search all surface vertices; constrain near the target slice.
    candidates=findall(i -> abs(W[2,i]-cy)<18.0*scale &&
                            (side==:left ? W[1,i]<cx-0.45*halfwidth : W[1,i]>cx+0.45*halfwidth),
                       axes(W,2))
    isempty(candidates) && error("No $(side) endpoint candidates near y=$(round(cy,digits=1)); check mesh axes")
    scores=[((W[1,i]-targetx)/20.0)^2 +
            ((W[2,i]-cy)/9.0)^2 +
            ((W[3,i]-targetz)/25.0)^2 for i in candidates]
    idx=candidates[argmin(scores)]
    return idx
end

# Geometry-only positioning at 60% of the left half and 40% of the right
# half, respecting the independently computed midline anchor.
function predict(W,F,fid)
    G=B.edge_graph(W,F)
    tree=KDTree(W)
    anchors,scale=midline_sites(W,F,fid,G,tree)
    positions=Dict{String,Vector{Float64}}()
    diagnostics=Dict{String,NamedTuple}()
    for (band,midlabel,lname,rname) in (("frontal","FZ","F3","F4"),
                                        ("parietal","PZ","P3","P4"))
        anchor=anchors[midlabel]
        l=endpoint_proxy(W,fid,anchor,:left,scale)
        r=endpoint_proxy(W,fid,anchor,:right,scale)
        snap=knn(tree,anchor,1,true)[1][1]
        localfid=Dict("LPA"=>copy(W[:,l]),"RPA"=>copy(W[:,r]))
        leftpath,llen=S.transverse_shortest_path(G,l,snap,W,localfid,anchor;
                                                  lambda=5.0,bandwidth=20*scale)
        rightpath,rlen=S.transverse_shortest_path(G,snap,r,W,localfid,anchor;
                                                   lambda=5.0,bandwidth=20*scale)
        positions[lname]=B.at_fraction(W,leftpath,0.60)
        positions[rname]=B.at_fraction(W,rightpath,0.40)
        left_right=positions[lname][1]<anchor[1]<positions[rname][1]
        diagnostics[band]=(arc_mm=llen+rlen,
                          midpoint_fraction=llen/(llen+rlen),
                          anchor_gap_mm=norm(W[:,snap]-anchor),
                          endpoint_left=copy(W[:,l]),
                          endpoint_right=copy(W[:,r]),
                          ordering=left_right)
    end
    return (positions=positions,anchors=anchors,diagnostics=diagnostics)
end

function run()
    V,F=B.read_obj(joinpath(ROOT,"bem","scalp_mesh.obj"))
    fid=B.read_fiducials(joinpath(ROOT,"bem","fsaverage-fiducials.fif"))
    center=vec(mean(V;dims=2))
    println("\n=== STAGE 13: EXPERIMENTAL F3/F4/P3/P4 LATERAL ARCS ===")
    println("Predictor receives mesh + NAS/LPA/RPA only. Endpoint proxies are geometric, not anatomical.")
    base=predict(V,F,fid)
    for band in ("frontal","parietal")
        d=base.diagnostics[band]
        @printf("%-9s arc %7.2f mm | crossing fraction %6.2f%% | anchor snap %.2f mm | ordering %s\n",
                band,d.arc_mm,100*d.midpoint_fraction,d.anchor_gap_mm,d.ordering ? "PASS" : "CHECK")
        @printf("          left endpoint  (%.1f, %.1f, %.1f) mm | right endpoint (%.1f, %.1f, %.1f) mm\n",
                d.endpoint_left...,d.endpoint_right...)
    end

    data,_=readdlm(joinpath(ROOT,"bem","electrodes_mapped.csv"),',',Any,'\n';header=true)
    names=uppercase.(strip.(string.(data[:,1])))
    reference=Dict(names[i]=>Float64.(vec(data[i,2:4])) for i in eachindex(names))
    println("Montage comparison on reference head (evaluation ONLY):")
    for label in LABELS
        p=base.positions[label]
        if haskey(reference,label)
            @printf("  %-2s (%.2f, %.2f, %.2f) mm | ref difference %.2f mm\n",
                    label,p...,norm(p-reference[label]))
        else
            @printf("  %-2s (%.2f, %.2f, %.2f) mm | montage reference unavailable\n",label,p...)
        end
    end

    output=joinpath(ROOT,"stage13_frontoparietal_results.csv")
    open(output,"w") do io
        println(io,"scenario,label,pred_x_mm,pred_y_mm,pred_z_mm,warped_baseline_x_mm,warped_baseline_y_mm,warped_baseline_z_mm,error_mm,arc_mm,crossing_fraction,anchor_snap_gap_mm,ordering_ok")
        for scenario in CASES
            W=S.warp_mesh(V,center,scenario)
            tfid=Dict(k=>S.warp(fid[k],center,scenario) for k in ("NAS","LPA","RPA"))
            result=predict(W,F,tfid)
            errors=Float64[]
            for label in LABELS
                band=startswith(label,"F") ? "frontal" : "parietal"
                d=result.diagnostics[band]
                pred=result.positions[label]
                expected=S.warp(base.positions[label],center,scenario)
                err=norm(pred-expected)
                push!(errors,err)
                @printf(io,"%s,%s,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%s\n",
                        scenario,label,pred...,expected...,err,d.arc_mm,
                        d.midpoint_fraction,d.anchor_gap_mm,string(d.ordering))
            end
            @printf("%-19s median/max %.2f / %.2f mm | frontal arc %.1f mm | parietal arc %.1f mm | ordering %s\n",
                    scenario,median(errors),maximum(errors),
                    result.diagnostics["frontal"].arc_mm,
                    result.diagnostics["parietal"].arc_mm,
                    all(d.ordering for d in values(result.diagnostics)) ? "PASS" : "CHECK")
            for label in LABELS
                band=startswith(label,"F") ? "frontal" : "parietal"
                expected=S.warp(base.positions[label],center,scenario)
                @printf("   %-2s adaptation gap %.2f mm\n",label,norm(result.positions[label]-expected))
            end
        end
    end
    println("Saved: ",output)
    println("WARNING: This is a geometry-proxy benchmark, not a validated clinical 10-20 algorithm.")
    println("A real new head still needs reliable NAS/LPA/RPA metadata and true inion/arc constraints.")
end

run()
end # module Stage13FrontoParietal
