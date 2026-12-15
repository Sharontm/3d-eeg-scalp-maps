module Stage15FrontoparietalDiagnostics
using LinearAlgebra, Statistics, DelimitedFiles, Printf
using NearestNeighbors
using GLMakie
using GeometryBasics
include(joinpath(@__DIR__, "test_frontoparietal_stage14_endpoints.jl"))
const A = Stage14FrontoParietalEndpoints
const S = A.S11
const B = A.B
const ROOT = @__DIR__
const MODES = A.MODES
const LABELS = A.LABELS

function reference_data()
    raw,_ = readdlm(joinpath(ROOT,"bem","electrodes_mapped.csv"), ',', Any, '\n'; header=true)
    names = uppercase.(strip.(string.(raw[:,1])))
    return Dict(names[i] => Float64.(vec(raw[i,2:4])) for i in eachindex(names))
end

# Midpoint of closest edge/vertex is unnecessary for this diagnostic: each
# prediction is interpolated ON a mesh edge; nearest-vertex gap is an upper
# bound, not an exact point-to-triangle distance.
function nearest_vertex_gaps(tree, positions)
    return Dict(label => knn(tree, positions[label], 1, true)[2][1] for label in LABELS)
end

function geometry_checks(p, anchors, cx)
    order = p["F3"][1] < anchors["FZ"][1] < p["F4"][1] &&
            p["P3"][1] < anchors["PZ"][1] < p["P4"][1]
    frontback = minimum((p["F3"][2],p["F4"][2])) >
                maximum((p["P3"][2],p["P4"][2]))
    sides = p["F3"][1] < cx && p["P3"][1] < cx &&
            p["F4"][1] > cx && p["P4"][1] > cx
    return order && frontback && sides
end

function view_candidates(V, F, baselines, ref)
    try
        pts = [GeometryBasics.Point3f(V[:,i]...) for i in axes(V,2)]
        faces = [GeometryBasics.TriangleFace{Int32}(Int32(a),Int32(b),Int32(c)) for (a,b,c) in F]
        head = GeometryBasics.Mesh(pts,faces)
        fig = GLMakie.Figure(size=(1500,600))
        for (j,mode) in enumerate(MODES)
            ax=GLMakie.Axis3(fig[1,j],title=mode,aspect=:data,viewmode=:fit,
                             azimuth=pi/2,elevation=0.25)
            GLMakie.mesh!(ax,head,color=GLMakie.RGBAf(0.75,0.78,0.82,0.28),transparency=true)
            pred=baselines[mode].positions
            for label in LABELS
                p=pred[label]
                GLMakie.scatter!(ax,[p[1]],[p[2]],[p[3]],color=:orange,markersize=13)
                GLMakie.text!(ax,[GeometryBasics.Point3f(p...)],text=[label],color=:black)
                if haskey(ref,label)
                    q=ref[label]
                    GLMakie.scatter!(ax,[q[1]],[q[2]],[q[3]],color=:dodgerblue,markersize=8)
                end
            end
        end
        GLMakie.Label(fig[2,1:3],"Orange = geometry-predicted | Blue = reference montage (comparison only)";
                      fontsize=18)
        display(fig)
        println("Displayed Stage 15 GLMakie comparison. Rotate each panel with mouse.")
    catch e
        @warn "Optional 3D viewer unavailable; CSV reports were still saved." exception=(e,catch_backtrace())
    end
end

function run()
    V,F=B.read_obj(joinpath(ROOT,"bem","scalp_mesh.obj"))
    fid=B.read_fiducials(joinpath(ROOT,"bem","fsaverage-fiducials.fif"))
    ref=reference_data()
    center=vec(mean(V;dims=2))
    baselines=Dict(mode=>A.predict(V,F,fid,mode) for mode in MODES)
    @printf("\n=== STAGE 15: F/P ELECTRODE PLACEMENT DIAGNOSTICS ===\n")
    println("Prespecified endpoint strategies only; electrode reference not used during placement.")
    println("Nearest-VERTEX gaps do not equal point-to-triangle distances.")

    detailpath=joinpath(ROOT,"stage15_fronto_parietal_candidates.csv")
    aggregatepath=joinpath(ROOT,"stage15_method_summary.csv")
    reports=NamedTuple[]
    open(detailpath,"w") do io
        println(io,"mode,scenario,label,pred_x_mm,pred_y_mm,pred_z_mm,warped_baseline_x_mm,warped_baseline_y_mm,warped_baseline_z_mm,synthetic_error_mm,nearest_vertex_gap_mm,baseline_reference_difference_mm,geometry_checks_pass")
        for scenario in S.CASES
            W=S.warp_mesh(V,center,scenario)
            f=Dict(k=>S.warp(fid[k],center,scenario) for k in ("NAS","LPA","RPA"))
            tree=KDTree(W)
            cx=(f["LPA"][1]+f["RPA"][1])/2
            for mode in MODES
                result=A.predict(W,F,f,mode)
                base=baselines[mode]
                gaps=nearest_vertex_gaps(tree,result.positions)
                check=geometry_checks(result.positions,result.anchors,cx)
                errors=Float64[]
                for label in LABELS
                    p=result.positions[label]
                    truth=S.warp(base.positions[label],center,scenario)
                    error_mm=norm(p-truth)
                    push!(errors,error_mm)
                    montgap=haskey(ref,label) ? norm(base.positions[label]-ref[label]) : NaN
                    @printf(io,"%s,%s,%s,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%s\n",
                        mode,scenario,label,p...,truth...,error_mm,gaps[label],montgap,string(check))
                end
                push!(reports,(mode=mode,scenario=scenario,median_error=median(errors),
                               max_error=maximum(errors),max_vertex_gap=maximum(values(gaps)),
                               geometry_ok=check))
            end
        end
    end

    open(aggregatepath,"w") do io
        println(io,"mode,scenario,median_synthetic_error_mm,max_synthetic_error_mm,max_nearest_vertex_gap_mm,geometry_checks_pass,baseline_median_reference_difference_mm")
        for mode in MODES
            basemed=median([norm(baselines[mode].positions[k]-ref[k]) for k in LABELS if haskey(ref,k)])
            @printf("\n%-13s baseline median reference difference: %.2f mm\n",mode,basemed)
            for r in reports
                r.mode == mode || continue
                @printf(io,"%s,%s,%.7f,%.7f,%.7f,%s,%.7f\n",r.mode,r.scenario,r.median_error,
                        r.max_error,r.max_vertex_gap,string(r.geometry_ok),basemed)
                @printf("  %-19s synthetic median/max %5.2f / %5.2f mm | max vertex gap %.2f mm | geometry %s\n",
                        r.scenario,r.median_error,r.max_error,r.max_vertex_gap,
                        r.geometry_ok ? "PASS" : "CHECK")
            end
        end
    end
    println("\nSaved: ", detailpath)
    println("Saved: ", aggregatepath)
    println("Reference mismatch, adaptation consistency and anatomical validity are DIFFERENT questions.")
    println("Stage 15 does not pick or tune a winner; inspect outputs and validate on new heads.")
    if get(ENV,"STAGE15_SHOW_3D","0") == "1"
        view_candidates(V,F,baselines,ref)
    else
        println("Optional 3D viewer: ENV[\"STAGE15_SHOW_3D\"]=\"1\"; include(\"test_frontoparietal_stage15_diagnostics.jl\")")
    end
end
run()
end
