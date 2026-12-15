module Stage10Midline
using LinearAlgebra, Statistics, Printf, DelimitedFiles

include(joinpath(@__DIR__, "test_midline_shape_adaptation.jl"))
const S = MidlineShapeAdaptation
const B = S.B
const ROOT = @__DIR__
const MODES = ("old", "scaled_proxy", "refined_graph")

# Vertex-id-invariant geometry-derived selection. Fiducials are provided metadata.
# Fixed millimetre gates in Stage 8 are replaced with a head-width-derived scale.
# This is a geometric proxy, not a medical landmark detector.
function scale_aware_anchors(W, fid)
    centerx = (fid["LPA"][1] + fid["RPA"][1])/2
    centery = (fid["LPA"][2] + fid["RPA"][2])/2
    width = norm(fid["LPA"] - fid["RPA"])
    width > 50 || error("Implausible interauricular span: $width mm")
    s = width / 165.0 # reference approximate span; gates scale with head width
    xtol = 12.0*s
    ytol = 65.0*s
    ztol = 15.0*s
    crown_options = findall(i -> abs(W[1,i]-centerx)<xtol &&
                                   abs(W[2,i]-centery)<ytol, axes(W,2))
    isempty(crown_options) && error("No crown proxy candidates")
    crown = crown_options[argmax(W[3,crown_options])]

    zref = fid["NAS"][3]
    ini_options = findall(i -> abs(W[1,i]-centerx)<xtol &&
                                abs(W[3,i]-zref)<ztol &&
                                W[2,i]<centery-25*s, axes(W,2))
    isempty(ini_options) && error("No posterior proxy candidates")
    inion = ini_options[argmin(W[2,ini_options])]
    return crown, inion, s
end

# Add an edge midpoint for every unique original edge; divide each triangle
# into 4 small triangles. This creates more possible mesh-edge paths WITHOUT
# using the known warp or matching vertex identifiers across heads.
function subdivide_once(W, faces)
    pts = NTuple{3,Float64}[(W[1,i],W[2,i],W[3,i]) for i in axes(W,2)]
    edge_mid = Dict{Tuple{Int,Int},Int}()
    function mid(a,b)
        key = minmax(a,b)
        get!(edge_mid,key) do
            pa,pb=pts[a],pts[b]
            push!(pts, ntuple(k -> (pa[k]+pb[k])/2, 3))
            length(pts)
        end
    end
    refined = NTuple{3,Int}[]
    sizehint!(refined,4*length(faces))
    for (a,b,c) in faces
        ab=mid(a,b); bc=mid(b,c); ca=mid(c,a)
        push!(refined,(a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca))
    end
    Q=Matrix{Float64}(undef,3,length(pts))
    for (i,p) in enumerate(pts)
        Q[:,i].=p
    end
    return Q,refined
end

function calc_route(W,F,fid; mode="old", prebuilt=nothing)
    mode in MODES || error("Invalid method: $mode")
    tree=B.KDTree(W)
    nearest(p)=B.knn(tree,p,1,true)[1][1]
    nas=nearest(fid["NAS"])
    cx=(fid["LPA"][1]+fid["RPA"][1])/2
    cy=(fid["LPA"][2]+fid["RPA"][2])/2
    if mode=="old"
        crown_candidates=findall(i -> abs(W[1,i]-cx)<12 && abs(W[2,i]-cy)<65, axes(W,2))
        isempty(crown_candidates) && error("No crown found in old mode")
        crown=crown_candidates[argmax(W[3,crown_candidates])]
        ini_candidates=findall(i -> abs(W[1,i]-cx)<12 &&
                                  abs(W[3,i]-fid["NAS"][3])<15 &&
                                  W[2,i]<cy-25, axes(W,2))
        isempty(ini_candidates) && error("No posterior point found in old mode")
        ini=ini_candidates[argmin(W[2,ini_candidates])]
        s=1.0
    else
        crown,ini,s=scale_aware_anchors(W,fid)
    end
    if mode=="refined_graph"
        Q,FF = isnothing(prebuilt) ? subdivide_once(W,F) : prebuilt
        # Midpoints are appended; original vertex IDs remain valid here.
    else
        Q,FF = W,F
    end
    G=B.edge_graph(Q,FF)
    # Scale-aware penalty bandwidth only in new methods; old reproduces Stage 8.
    bandwidth = mode=="old" ? 15.0 : 15.0*s
    p1,l1=B.shortest_path(G,nas,crown,Q,cx;lambda=15.0,width_mm=bandwidth)
    p2,l2=B.shortest_path(G,crown,ini,Q,cx;lambda=15.0,width_mm=bandwidth)
    path=vcat(p1,p2[2:end])
    L=l1+l2
    pos=Dict(label=>B.at_fraction(Q,path,f) for (label,f) in S.SITES)
    lateral=abs.(Q[1,path] .- cx)
    return (positions=pos, arc=L, lateral_max=maximum(lateral),
            crown_fraction=l1/L, inion=W[:,ini], crown=W[:,crown],
            width_scale=s, nroute=length(path))
end

function run()
    V,F=B.read_obj(joinpath(ROOT,"bem","scalp_mesh.obj"))
    fid=B.read_fiducials(joinpath(ROOT,"bem","fsaverage-fiducials.fif"))
    center=vec(mean(V;dims=2))
    # Separate baselines prevent an artificial gain from choosing a different
    # original target. The original Stage-7 baseline is ALSO reported below.
    base=Dict(mode=>calc_route(V,F,fid;mode=mode) for mode in MODES)
    original_stage7=base["old"].positions
    csv=joinpath(ROOT,"midline_stage10_results.csv")

    @printf("\n=== STAGE 10: LANDMARK PROXY + REFINED ROUTE ===\n")
    @printf("Original mesh: %d vertices / %d triangles\n",size(V,2),length(F))
    println("Prediction uses target mesh and supplied NAS/LPA/RPA only.")
    println("Inion remains an unverified geometric proxy. No electrode truth enters prediction.\n")
    open(csv,"w") do io
        println(io,"scenario,mode,label,fraction,pred_x_mm,pred_y_mm,pred_z_mm,truth_x_mm,truth_y_mm,truth_z_mm,within_method_error_mm,stage7_truth_error_mm,inion_proxy_error_mm,arc_mm,crown_fraction,lateral_max_mm,route_vertices")
        for scenario in S.SCENARIOS
            W=S.make_shape(V,center,scenario)
            target_fid=Dict(k=>S.synthetic_point(fid[k],center,scenario) for k in ("NAS","LPA","RPA"))
            # Exact deformation only creates a held-out test target; it is not
            # provided to calc_route().
            for mode in MODES
                expected_inion = S.synthetic_point(
                    base[mode].inion, center, scenario
                )
                result = calc_route(W, F, target_fid; mode=mode)
                errs=Float64[]; stage7errs=Float64[]
                for (label,f) in S.SITES
                    truth=S.synthetic_point(base[mode].positions[label],center,scenario)
                    truth7=S.synthetic_point(original_stage7[label],center,scenario)
                    p=result.positions[label]
                    err=norm(p-truth)
                    err7=norm(p-truth7)
                    push!(errs,err); push!(stage7errs,err7)
                    inierr=norm(result.inion-expected_inion)
                    @printf(io,"%s,%s,%s,%.2f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d\n",
                        scenario,mode,label,f,p...,truth...,err,err7,inierr,
                        result.arc,result.crown_fraction,result.lateral_max,result.nroute)
                end
                @printf("%-19s %-14s stability med/max %5.2f / %5.2f mm | vs Stage7 truth med %5.2f mm | inion proxy drift %5.2f mm | lateral max %5.2f mm\n",
                    scenario,mode,median(errs),maximum(errs),median(stage7errs),
                    norm(result.inion-expected_inion),result.lateral_max)
            end
        end
    end
    println("\nSaved: ",csv)
    println("Stability error = predicted position vs transformed SAME-method original position.")
    println("Stage7 truth error = comparison against transformed original old-method positions.")
    println("Neither score certifies anatomical 10-20 accuracy.")
    println("Known synthetic deformation is never passed to calc_route().")
end

run()
end # module
