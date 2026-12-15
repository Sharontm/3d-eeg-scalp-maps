module MidlineShapeAdaptation
using LinearAlgebra, Statistics, Printf

# Reuse tested mesh I/O, FIF reading, graph + heap and path methods.
include(joinpath(@__DIR__, "test_midline_1020_constrained.jl"))
const B = Midline1020Constrained

const SCENARIOS = ("original", "larger_10pct", "wider_15pct", "longer_12pct", "smooth_asymmetry")
const SITES = (("FPZ",0.10),("FZ",0.30),("CZ",0.50),("PZ",0.70),("OZ",0.90))

# These functions generate ONLY the synthetic test data and held-out oracle.
function synthetic_point(p, center, scenario)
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
    error("Unknown scenario: $scenario")
end

function make_shape(V, center, scenario)
    W = similar(V)
    for i in axes(V,2)
        W[:,i] = synthetic_point(V[:,i],center,scenario)
    end
    W
end

# This receives ONLY the target mesh, its faces, and three supplied landmarks.
# No deformation parameters, original mesh or montage positions enter this function.
function predict_positions(W,F,fid; verbose=false)
    tree = B.KDTree(W)
    near(p) = B.knn(tree,p,1,true)[1][1]
    nas = near(fid["NAS"])
    centerx = (fid["LPA"][1]+fid["RPA"][1])/2
    centery = (fid["LPA"][2]+fid["RPA"][2])/2
    crown_options = findall(i -> abs(W[1,i]-centerx)<12 && abs(W[2,i]-centery)<65, axes(W,2))
    isempty(crown_options) && error("Crown proxy not found")
    crown = crown_options[argmax(W[3,crown_options])]
    zref=fid["NAS"][3]
    ini_options = findall(i -> abs(W[1,i]-centerx)<12 && abs(W[3,i]-zref)<15 && W[2,i]<centery-25, axes(W,2))
    isempty(ini_options) && error("Inion proxy not found")
    ini = ini_options[argmin(W[2,ini_options])]
    graph=B.edge_graph(W,F)
    p1,l1=B.shortest_path(graph,nas,crown,W,centerx; lambda=15.0,width_mm=15.0)
    p2,l2=B.shortest_path(graph,crown,ini,W,centerx; lambda=15.0,width_mm=15.0)
    path=vcat(p1,p2[2:end])
    L=l1+l2
    lateral=abs.(W[1,path] .- centerx)
    locations=Dict(label=>B.at_fraction(W,path,f) for (label,f) in SITES)
    verbose && @printf("NAS snap=%.2f mm, crown at %.1f%%, max lateral=%.2f mm\n", norm(W[:,nas]-fid["NAS"]), 100*l1/L, maximum(lateral))
    return (positions=locations, arc_mm=L, crown_fraction=l1/L,
            max_lateral_mm=maximum(lateral), nas_snap_mm=norm(W[:,nas]-fid["NAS"]))
end

function run()
    root=@__DIR__
    mesh_path=joinpath(root,"bem","scalp_mesh.obj")
    fid_path=joinpath(root,"bem","fsaverage-fiducials.fif")
    V,F=B.read_obj(mesh_path)
    fid=B.read_fiducials(fid_path)
    center=vec(mean(V;dims=2))
    baseline=predict_positions(V,F,fid)
    println("\n=== STAGE 8: GEODESIC MIDLINE SHAPE-ADAPTATION BENCHMARK ===")
    println("Target predictions use mesh geometry + supplied NAS/LPA/RPA only.")
    println("Synthetic landmark metadata and test truth use known deformation;")
    println("the predictor itself never receives that deformation or electrode truth.")
    out=joinpath(root,"midline_shape_adaptation_results.csv")
    open(out,"w") do io
        println(io,"scenario,label,fraction,pred_x_mm,pred_y_mm,pred_z_mm,truth_x_mm,truth_y_mm,truth_z_mm,error_mm,arc_mm,crown_fraction,max_path_lateral_mm,nas_snap_mm")
        for scenario in SCENARIOS
            W=make_shape(V,center,scenario)
            # In a real application these would come from anatomy metadata or a detector.
            synthetic_fid=Dict(k=>synthetic_point(fid[k],center,scenario) for k in ("NAS","LPA","RPA"))
            pred=predict_positions(W,F,synthetic_fid)
            errors=Float64[]
            for (label,f) in SITES
                # Ground truth is withheld from predict_positions().
                truth=synthetic_point(baseline.positions[label],center,scenario)
                p=pred.positions[label]
                err=norm(p-truth)
                push!(errors,err)
                @printf(io,"%s,%s,%.2f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", scenario,label,f,p...,truth...,err,pred.arc_mm,pred.crown_fraction,pred.max_lateral_mm,pred.nas_snap_mm)
            end
            @printf("%-19s  median/max position error = %6.2f / %6.2f mm | arc = %7.1f mm | crown = %5.1f%% | lateral max = %5.1f mm\n",scenario,median(errors),maximum(errors),pred.arc_mm,100*pred.crown_fraction,pred.max_lateral_mm)
        end
    end
    println("Saved: ",out)
    println("IMPORTANT: Error measures stability against warped Stage-7 candidates, NOT clinical anatomical accuracy.")
    println("The synthetic landmarks are provided as metadata; automatic landmark detection remains future work.")
end

run()
end # module
