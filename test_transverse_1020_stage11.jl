module Stage11Transverse
using LinearAlgebra, Statistics, DelimitedFiles, Printf

include(joinpath(@__DIR__, "test_midline_1020_constrained.jl"))
const B = Midline1020Constrained
const ROOT = @__DIR__
const CASES = ("original", "larger_10pct", "wider_15pct", "longer_12pct", "smooth_asymmetry")
const SITES = (("C3", 0.30), ("CZ", 0.50), ("C4", 0.70))

# Synthetic test generator ONLY. Never called by infer_transverse().
function warp(p, center, scenario)
    q = p .- center
    if scenario == "original"
        return copy(p)
    elseif scenario == "larger_10pct"
        return center .+ 1.10 .* q
    elseif scenario == "wider_15pct"
        return center .+ [1.15*q[1], q[2], q[3]]
    elseif scenario == "longer_12pct"
        return center .+ [q[1], 1.12*q[2], q[3]]
    elseif scenario == "smooth_asymmetry"
        x,y,z = q
        cap = 1/(1+exp(-clamp(z/15.0,-30.0,30.0)))
        return p .+ [7*cap*tanh(y/65), 5*cap*tanh(x/65), 3*cap*(x/90)^2]
    end
    error("Unknown test scenario: $scenario")
end

function warp_mesh(V, center, scenario)
    W = similar(V)
    for i in axes(V,2)
        W[:,i] = warp(V[:,i], center, scenario)
    end
    return W
end

# Same scale-aware anchor rules as the Stage 10 scaled_proxy variant.
function scale_aware_anchors(W, fid)
    cx = (fid["LPA"][1]+fid["RPA"][1])/2
    cy = (fid["LPA"][2]+fid["RPA"][2])/2
    span = norm(fid["LPA"]-fid["RPA"])
    span > 50 || error("Unreasonable LPA/RPA span: $span mm")
    s = span / 165.0
    cr = findall(i -> abs(W[1,i]-cx)<12*s && abs(W[2,i]-cy)<65*s, axes(W,2))
    isempty(cr) && error("No geometric crown candidates")
    crown = cr[argmax(W[3,cr])]
    ir = findall(i -> abs(W[1,i]-cx)<12*s &&
                        abs(W[3,i]-fid["NAS"][3])<15*s &&
                        W[2,i]<cy-25*s, axes(W,2))
    isempty(ir) && error("No posterior proxy candidates: cannot estimate Cz")
    inion = ir[argmin(W[2,ir])]
    return crown, inion, s, cx
end

# Cost of a transverse edge: favor a coronal path near the curved Y reference.
# This is a geometric prior, NOT a measured anatomical transverse arc.
function transverse_shortest_path(G, src, dst, W, fid, cz_point; lambda=5.0, bandwidth=20.0)
    x0 = cz_point[1]
    y0 = cz_point[2]
    xl, yl = fid["LPA"][1], fid["LPA"][2]
    xr, yr = fid["RPA"][1], fid["RPA"][2]
    function expected_y(x)
        if x <= x0
            t = clamp((x0-x)/max(x0-xl, 1e-6),0.0,1.0)
            return y0 + (yl-y0)*t^2
        else
            t = clamp((x-x0)/max(xr-x0, 1e-6),0.0,1.0)
            return y0 + (yr-y0)*t^2
        end
    end
    d=fill(Inf,length(G)); parent=zeros(Int,length(G))
    d[src]=0.0
    heap=Tuple{Float64,Int}[(0.0,src)]
    while !isempty(heap)
        du,u=B.heappop!(heap)
        du>d[u] && continue
        u==dst && break
        for (v,len) in G[u]
            yu=abs(W[2,u]-expected_y(W[1,u]))
            yv=abs(W[2,v]-expected_y(W[1,v]))
            offset=(yu+yv)/2
            cost=len*(1 + lambda*(offset/bandwidth)^2)
            alt=du+cost
            if alt<d[v]
                d[v]=alt
                parent[v]=u
                B.heappush!(heap,(alt,v))
            end
        end
    end
    isfinite(d[dst]) || error("Transverse path disconnected")
    path=[dst]
    while path[end] != src
        p=parent[path[end]]
        p>0 || error("Failed to reconstruct transverse path")
        push!(path,p)
    end
    reverse!(path)
    actual_length=sum(norm(W[:,path[i+1]]-W[:,path[i]]) for i in 1:(length(path)-1))
    return path, actual_length
end

# Inputs ONLY the new mesh and its anatomical metadata; no oracle inputs.
function infer_transverse(W,F,fid)
    tree=B.KDTree(W)
    near(p)=B.knn(tree,p,1,true)[1][1]
    LPA=near(fid["LPA"])
    RPA=near(fid["RPA"])
    NAS=near(fid["NAS"])
    LPA != RPA || error("Left and right fiducials snapped to same vertex")
    crown, inion, scale, cx = scale_aware_anchors(W,fid)
    G=B.edge_graph(W,F)
    p1,l1=B.shortest_path(G,NAS,crown,W,cx;lambda=15.0,width_mm=15*scale)
    p2,l2=B.shortest_path(G,crown,inion,W,cx;lambda=15.0,width_mm=15*scale)
    midline=vcat(p1,p2[2:end])
    CZ=B.at_fraction(W,midline,0.50)
    cz_vertex=near(CZ)

    leftpath,left_len=transverse_shortest_path(G,LPA,cz_vertex,W,fid,CZ;
                                              lambda=5.0,bandwidth=20*scale)
    rightpath,right_len=transverse_shortest_path(G,cz_vertex,RPA,W,fid,CZ;
                                                lambda=5.0,bandwidth=20*scale)
    route=vcat(leftpath,rightpath[2:end])
    length(route)>2 || error("Degenerate transverse route")
    total=left_len+right_len
    pos=Dict(label=>B.at_fraction(W,route,f) for (label,f) in SITES)
    midpoint_offset=norm(pos["CZ"]-CZ)
    left_right_ok=pos["C3"][1] < pos["CZ"][1] < pos["C4"][1]
    max_anterior_deviation=maximum(abs.(W[2,route] .- CZ[2]))
    return (positions=pos,cz_midline=CZ,arc=total,
            cz_fraction=left_len/total,cz_midpoint_offset=midpoint_offset,
            ordering_ok=left_right_ok, max_y_spread=max_anterior_deviation,
            LPA_gap=norm(W[:,LPA]-fid["LPA"]),RPA_gap=norm(W[:,RPA]-fid["RPA"]),
            path=route)
end

function run()
    V,F=B.read_obj(joinpath(ROOT,"bem","scalp_mesh.obj"))
    fid=B.read_fiducials(joinpath(ROOT,"bem","fsaverage-fiducials.fif"))
    data,_=readdlm(joinpath(ROOT,"bem","electrodes_mapped.csv"),',',Any,'\n';header=true)
    labels=uppercase.(strip.(string.(data[:,1])))
    coords=Float64.(data[:,2:4])
    reference=Dict(labels[i]=>vec(coords[i,:]) for i in eachindex(labels))
    all(haskey(reference,k) for k in ("C3","CZ","C4")) || error("Expected C3/CZ/C4 in reference CSV")
    center=vec(mean(V;dims=2))
    base=infer_transverse(V,F,fid)
    println("\n=== STAGE 11 — TRANSVERSE 10-20 C3/C4 BENCHMARK ===")
    @printf("Reference head: %d vertices, %d faces; transverse arc %.2f mm\n",size(V,2),length(F),base.arc)
    @printf("Cz waypoint at %.2f%% of transverse arc; midpoint mismatch %.2f mm\n",100*base.cz_fraction,base.cz_midpoint_offset)
    @printf("LPA/RPA snap gaps: %.2f / %.2f mm\n",base.LPA_gap,base.RPA_gap)
    println("Original-head comparison to withheld montage (may include display offset):")
    for (label,f) in SITES
        @printf("  %-2s  %2.0f%%  (%.2f, %.2f, %.2f) mm | reference difference %.2f mm\n",
                label,100*f,base.positions[label]...,norm(base.positions[label]-reference[label]))
    end
    println("\nSynthetic adaptation errors relative to WARPED BASELINE CANDIDATES:")
    out=joinpath(ROOT,"stage11_transverse_results.csv")
    open(out,"w") do io
        println(io,"scenario,label,fraction,pred_x_mm,pred_y_mm,pred_z_mm,truth_x_mm,truth_y_mm,truth_z_mm,error_mm,arc_mm,cz_fraction,cz_midpoint_offset_mm,ordering_ok")
        for scenario in CASES
            W=warp_mesh(V,center,scenario)
            targetfid=Dict(k=>warp(fid[k],center,scenario) for k in ("NAS","LPA","RPA"))
            result=infer_transverse(W,F,targetfid)
            errors=Float64[]
            for (label,f) in SITES
                expected=warp(base.positions[label],center,scenario)
                pred=result.positions[label]
                err=norm(pred-expected)
                push!(errors,err)
                @printf(io,"%s,%s,%.2f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%s\n",
                        scenario,label,f,pred...,expected...,err,result.arc,
                        result.cz_fraction,result.cz_midpoint_offset,string(result.ordering_ok))
            end
            @printf("%-19s median/max %.2f / %.2f mm | Cz midpoint offset %.2f mm | arc %.1f mm | ordering %s\n",
                    scenario,median(errors),maximum(errors),result.cz_midpoint_offset,
                    result.arc,result.ordering_ok ? "PASS" : "CHECK")
            result.cz_midpoint_offset>8 && println("  WARNING: transverse arc 50% point differs substantially from midline Cz")
        end
    end
    println("Saved: ",out)
    println("This tests reproducibility under synthetic warps, NOT clinical accuracy or automatic landmark detection.")
    println("Predictions use only each target mesh plus NAS/LPA/RPA metadata.")
end

run()
end # module
