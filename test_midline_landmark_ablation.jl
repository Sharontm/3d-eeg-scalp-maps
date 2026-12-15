module MidlineLandmarkAblation
using LinearAlgebra, Statistics, Printf

include(joinpath(@__DIR__, "test_midline_shape_adaptation.jl"))
const S = MidlineShapeAdaptation
const B = S.B

const MODES = ("proxy_both", "supplied_inion", "supplied_inion_crown")

function find_proxy_anchors(W, fid)
    centerx = (fid["LPA"][1] + fid["RPA"][1]) / 2
    centery = (fid["LPA"][2] + fid["RPA"][2]) / 2
    crown_options = findall(i -> abs(W[1,i]-centerx)<12 && abs(W[2,i]-centery)<65, axes(W,2))
    isempty(crown_options) && error("No crown proxy")
    crown = crown_options[argmax(W[3,crown_options])]
    zref = fid["NAS"][3]
    ini_options = findall(i -> abs(W[1,i]-centerx)<12 && abs(W[3,i]-zref)<15 && W[2,i]<centery-25, axes(W,2))
    isempty(ini_options) && error("No inion proxy")
    ini = ini_options[argmin(W[2,ini_options])]
    return crown, ini
end

function place_midline(W, F, fid; ini_metadata=nothing, crown_metadata=nothing)
    tree = B.KDTree(W)
    nearest(p) = B.knn(tree, p, 1, true)[1][1]
    nas = nearest(fid["NAS"])
    proxy_crown, proxy_inion = find_proxy_anchors(W, fid)
    crown = isnothing(crown_metadata) ? proxy_crown : nearest(crown_metadata)
    ini   = isnothing(ini_metadata) ? proxy_inion : nearest(ini_metadata)
    centerx = (fid["LPA"][1] + fid["RPA"][1]) / 2
    graph = B.edge_graph(W,F)
    p1,l1 = B.shortest_path(graph,nas,crown,W,centerx; lambda=15.0,width_mm=15.0)
    p2,l2 = B.shortest_path(graph,crown,ini,W,centerx; lambda=15.0,width_mm=15.0)
    path = vcat(p1,p2[2:end])
    lateral = abs.(W[1,path] .- centerx)
    placements = Dict(label=>B.at_fraction(W,path,f) for (label,f) in S.SITES)
    return (positions=placements, arc_mm=l1+l2, crown_fraction=l1/(l1+l2),
            lateral_max=maximum(lateral), crown_idx=crown, inion_idx=ini,
            crown_proxy_gap_mm=norm(W[:,proxy_crown]-W[:,crown]),
            inion_proxy_gap_mm=norm(W[:,proxy_inion]-W[:,ini]))
end

function run()
    root = @__DIR__
    V,F = B.read_obj(joinpath(root,"bem","scalp_mesh.obj"))
    fid = B.read_fiducials(joinpath(root,"bem","fsaverage-fiducials.fif"))
    center = vec(mean(V; dims=2))

    # The two original anatomical landmarks below are ONLY controlled-test
    # metadata for modes B/C. They are estimated ONCE from the original mesh.
    # This is not a validated inion or a clinical crown measurement.
    baseline_crown, baseline_ini = find_proxy_anchors(V, fid)
    reference_crown = copy(V[:,baseline_crown])
    reference_ini = copy(V[:,baseline_ini])
    baseline = place_midline(V,F,fid)

    output = joinpath(root,"midline_landmark_ablation_results.csv")
    println("\n=== STAGE 9: LANDMARK ERROR ABLATION ===")
    println("Three prediction modes: proxy_both, supplied_inion, supplied_inion_crown")
    println("Supplied landmarks are transformed baseline proxies (TEST METADATA), not detected automatically.")
    println("Reference electrodes are withheld from prediction and used for scoring only.")
    open(output,"w") do io
        println(io,"scenario,mode,label,fraction,pred_x_mm,pred_y_mm,pred_z_mm,truth_x_mm,truth_y_mm,truth_z_mm,error_mm,arc_mm,crown_fraction,lateral_max_mm,crown_proxy_gap_mm,inion_proxy_gap_mm")
        for scenario in S.SCENARIOS
            W = S.make_shape(V,center,scenario)
            transformed_fid = Dict(k => S.synthetic_point(fid[k],center,scenario) for k in ("NAS","LPA","RPA"))
            true_ini = S.synthetic_point(reference_ini,center,scenario)
            true_crown = S.synthetic_point(reference_crown,center,scenario)
            for mode in MODES
                extra_ini = mode == "proxy_both" ? nothing : true_ini
                extra_crown = mode == "supplied_inion_crown" ? true_crown : nothing
                result = place_midline(W,F,transformed_fid; ini_metadata=extra_ini,crown_metadata=extra_crown)
                errors = Float64[]
                for (label,fraction) in S.SITES
                    truth = S.synthetic_point(baseline.positions[label],center,scenario)
                    predicted = result.positions[label]
                    err = norm(predicted-truth)
                    push!(errors,err)
                    @printf(io,"%s,%s,%s,%.2f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",scenario,mode,label,fraction,predicted...,truth...,err,result.arc_mm,result.crown_fraction,result.lateral_max,result.crown_proxy_gap_mm,result.inion_proxy_gap_mm)
                end
                @printf("%-19s %-22s median/max = %5.2f / %5.2f mm | lateral max = %5.1f mm | proxy gaps crown/inion = %5.1f / %5.1f mm\n", scenario,mode,median(errors),maximum(errors),result.lateral_max,result.crown_proxy_gap_mm,result.inion_proxy_gap_mm)
            end
        end
    end
    println("Saved: ",output)
    println("Interpretation: If supplying landmark metadata sharply reduces errors, landmark estimates are a major bottleneck.")
    println("If errors remain, route selection and graph discretization also contribute.")
    println("CAUTION: Baseline crown/inion are heuristic proxies; this is stability testing, not anatomical accuracy.")
end

run()
end # module
