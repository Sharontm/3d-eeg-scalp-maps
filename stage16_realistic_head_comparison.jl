module Stage16RealisticHead
using FileIO, MeshIO, GeometryBasics, GLMakie
using LinearAlgebra, Statistics, DelimitedFiles, NearestNeighbors, TOML, Printf

const ROOT = @__DIR__
const STAGE = "stage16"

# Earlier project modules print their own benchmark results during include.
include(joinpath(ROOT, "test_frontoparietal_stage13.jl"))
const FP = Stage13FrontoParietal
const TR = FP.S
const BASE = FP.B

function mri_affine()
    reg = TOML.parsefile(joinpath(ROOT,"registration_scalp_refined.toml"))
    rows = reg["affine_4x4_rows"]
    size_rows_ok = length(rows)==4 && all(length(r)==4 for r in rows)
    size_rows_ok || error("Expected affine_4x4_rows as 4 rows x 4 columns")
    A = [Float64(rows[i][j]) for i in 1:4,j in 1:4]
    isapprox(A[4,:],[0,0,0,1];atol=1e-6) || error("Unexpected affine last row")
    A
end

function transform_point(p, A)
    x,y,z = Float64(p[1]),Float64(p[2]),Float64(p[3])
    return [A[1,1]*x+A[1,2]*y+A[1,3]*z+A[1,4],
            A[2,1]*x+A[2,2]*y+A[2,3]*z+A[2,4],
            A[3,1]*x+A[3,2]*y+A[3,3]*z+A[3,4]]
end

function read_montage()
    raw,_ = readdlm(joinpath(ROOT,"bem","electrodes_mapped.csv"),',',Any,'\n';header=true)
    labels = uppercase.(strip.(string.(raw[:,1])))
    length(unique(labels)) == length(labels) || error("Duplicate montage labels")
    electrodes=Dict(labels[i]=>Float64.(vec(raw[i,2:4])) for i in eachindex(labels))
    return labels,electrodes
end

# Compute a small number of new geometry-driven sites from previously
# developed fsaverage paths. NO reference EEG positions enter these methods.
function stage_candidates()
    V,F=BASE.read_obj(joinpath(ROOT,"bem","scalp_mesh.obj"))
    fid=BASE.read_fiducials(joinpath(ROOT,"bem","fsaverage-fiducials.fif"))
    G=BASE.edge_graph(V,F)
    tree=KDTree(V)
    mid,_=FP.midline_sites(V,F,fid,G,tree)
    crown,inion,s,cx=TR.scale_aware_anchors(V,fid)
    nas=knn(tree,fid["NAS"],1,true)[1][1]
    p1,_=BASE.shortest_path(G,nas,crown,V,cx;lambda=15.0,width_mm=15*s)
    p2,_=BASE.shortest_path(G,crown,inion,V,cx;lambda=15.0,width_mm=15*s)
    route=vcat(p1,p2[2:end])
    computed=Dict{String,Vector{Float64}}()
    for (name,t) in (("FPZ",0.10),("FZ",0.30),("CZ",0.50),("PZ",0.70),("OZ",0.90))
        computed[name] = BASE.at_fraction(V,route,t)
    end
    central=TR.infer_transverse(V,F,fid)
    # Stage-11 full-arc C3/C4; preserve the sagittal CZ instead of
    # replacing it with Stage-11's transverse 50% location.
    computed["C3"]=central.positions["C3"]
    computed["C4"]=central.positions["C4"]
    local_fp=FP.predict(V,F,fid)
    merge!(computed,local_fp.positions) # F3 F4 P3 P4 only
    return computed
end

function build_realistic_samples(mesh, A, montage; projection_limit=320_000, display_faces=115_000)
    rawpts=GeometryBasics.coordinates(mesh)
    rawfaces=GeometryBasics.faces(mesh)
    n=length(rawpts)
    nf=length(rawfaces)
    println("Realistic STL: $n coordinate entries, $nf faces")

    # Pool STL coordinate entries with a deterministic stride for NN search.
    # Extra point sampling near each input electrode is NOT an oracle search;
    # all vertices are sampled geometrically, with a higher scalp-z filter.
    low_z=minimum(p[3] for p in values(montage)) - 14.0
    stride=max(1,cld(n,projection_limit))
    pool=NTuple{3,Float64}[]
    sizehint!(pool,cld(n,stride))
    for i in 1:stride:n
        q=transform_point(rawpts[i],A)
        q[3]>=low_z || continue
        push!(pool,(q[1],q[2],q[3]))
    end
    length(pool)>10_000 || error("Insufficient projection samples above scalp floor; check registration")
    P=Matrix{Float64}(undef,3,length(pool))
    for (i,p) in enumerate(pool)
        P[:,i].=p
    end
    tree=KDTree(P)
    println("Projection vertices: $(size(P,2)); scalp-z threshold: $(round(low_z; digits=1)) mm")

    # Triangle decimation ONLY for visualization. Preserve original STL faces
    # for displayed triangles; do not generate fake triangle connections.
    fstep=max(1,cld(nf,display_faces))
    points=Point3f[]
    faces=GeometryBasics.TriangleFace{Int32}[]
    sizehint!(points,3*cld(nf,fstep))
    sizehint!(faces,cld(nf,fstep))
    for k in 1:fstep:nf
        f=rawfaces[k]
        if length(f) != 3
            continue
        end
        baseid=Int32(length(points))
        for idx in f
            q = transform_point(rawpts[idx], A)
            push!(points,Point3f(q[1],q[2],q[3]))
        end
        push!(faces,GeometryBasics.TriangleFace{Int32}(baseid+1,baseid+2,baseid+3))
    end
    println("Viewer triangles: $(length(faces)) / $nf (display-only subsample)")
    return GeometryBasics.Mesh(points,faces),P,tree
end

function project_all(src::Dict{String,Vector{Float64}}, tree, pool)
    result=Dict{String,Vector{Float64}}()
    gaps=Dict{String,Float64}()
    for (label,p) in src
        inds,dist=knn(tree,p,1,true)
        result[label]=copy(pool[:,inds[1]])
        gaps[label]=dist[1]
    end
    return result,gaps
end

function lifted(p,center;mm=2.0)
    d=p.-center
    return p .+ (mm/max(norm(d),eps())) .* d
end

function export_csv(file,labels,baseline,updated,baseline_gap,updated_gap,generated)
    open(file,"w") do io
        println(io,"label,original_x_mm,original_y_mm,original_z_mm,stage16_x_mm,stage16_y_mm,stage16_z_mm,displacement_mm,original_snap_gap_mm,stage16_snap_gap_mm,source_method")
        for label in labels
            a=baseline[label]; b=updated[label]
            @printf(io,"%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%s\n",
                    label,a...,b...,norm(b-a),baseline_gap[label],updated_gap[label],
                    label in generated ? "geometry_stage10_11_13_then_STL_snap" : "unchanged_reference_then_STL_snap")
        end
    end
end

function stage_viewer(head,labels,baseline,updated,updated_labels,baseline_gap,updated_gap,center)
    GLMakie.activate!(inline=false)
    fig=Figure(size=(1580,850))
    ax1=Axis3(fig[1,1];title="A · Original 28-channel projection",aspect=:data,viewmode=:fit,
              azimuth=pi/2,elevation=0.25)
    ax2=Axis3(fig[1,2];title="B · Geometry-derived subset on realistic STL",aspect=:data,viewmode=:fit,
              azimuth=pi/2,elevation=0.25)
    for ax in (ax1,ax2)
        mesh!(ax,head;color=RGBAf(0.75,0.78,0.82,0.58),transparency=true,shading=false)
        hidedecorations!(ax);hidespines!(ax)
    end
    ordered=collect(labels)
    origpts=[Point3f(lifted(baseline[k],center)...) for k in ordered]
    newpts=[Point3f(lifted(updated[k],center)...) for k in ordered]
    scatter!(ax1,origpts;color=:dodgerblue,markersize=13)
    scatter!(ax2,newpts;color=[k in updated_labels ? :orange : :dodgerblue for k in ordered],markersize=13)
    # Labels for computed subset. Unchanged electrodes remain blue.
    for k in ordered
        if k in updated_labels
            text!(ax1,[Point3f(lifted(baseline[k],center;mm=4.0)...)];text=[k],fontsize=12,color=:black)
            text!(ax2,[Point3f(lifted(updated[k],center;mm=4.0)...)];text=[k],fontsize=12,color=:black)
        end
    end
    controls=fig[2,1:2]=GridLayout()
    presets=(("Front",pi/2,0.10),("Side",0.0,0.12),("Back",-pi/2,0.10),
             ("Top",pi/2,pi/2-0.02),("Three-quarter",pi/4,0.40))
    for (j,(name,az,el)) in enumerate(presets)
        button=Button(fig;label=name)
        controls[1,j]=button
        on(button.clicks) do _
            for ax in (ax1,ax2)
                ax.azimuth[]=az
                ax.elevation[]=el
            end
        end
    end
    snapbtn=Button(fig;label="Save screenshot PNG")
    controls[1,6]=snapbtn
    on(snapbtn.clicks) do _
        path=joinpath(ROOT,"stage16_realistic_head_comparison.png")
        save(path,fig)
        println("Saved screenshot: $path")
    end
    Label(fig[3,1:2],"Blue = original/projection or unchanged channels  |  Orange = recalculated Stage 10/11/13 sites  |  STL is the displayed geometry  |  Markers lifted 2 mm for visibility",fontsize=15)
    display(GLMakie.Screen(),fig)
    return fig
end

function run()
    required=(joinpath(ROOT,"head_model","realistic_head.stl"),
              joinpath(ROOT,"registration_scalp_refined.toml"),
              joinpath(ROOT,"bem","scalp_mesh.obj"),
              joinpath(ROOT,"bem","fsaverage-fiducials.fif"),
              joinpath(ROOT,"bem","electrodes_mapped.csv"))
    for file in required
        isfile(file) || error("Missing file: $file")
    end
    println("\n=== STAGE 16 — REALISTIC HEAD VISUAL COMPARISON ===")
    labels,ref=read_montage()
    generated=stage_candidates()
    target=copy(ref)
    changed=Set{String}()
    for (k,v) in generated
        if haskey(target,k)
            target[k]=v
            push!(changed,k)
        end
    end
    println("Existing electrodes: $(length(labels)); replaced with geometry-derived predictions: $(length(changed))")
    println("Changed labels: ",join(sort(collect(changed)),", "))
    println("Unchanged labels are NOT independently inferred")

    A=mri_affine()
    raw=FileIO.load(joinpath(ROOT,"head_model","realistic_head.stl"))
    mesh,pool,tree=build_realistic_samples(raw,A,ref)
    original,ogap=project_all(ref,tree,pool)
    updated,ngap=project_all(target,tree,pool)
    gaps=[ngap[k] for k in changed]
    distances=[norm(updated[k]-original[k]) for k in changed]
    @printf("Calculated-site displacement: median %.2f mm, max %.2f mm\n",median(distances),maximum(distances))
    @printf("Calculated-site projection gap to sampled STL vertex: median %.2f mm, max %.2f mm\n",median(gaps),maximum(gaps))
    for k in sort(collect(changed))
        @printf("  %-4s moved %6.2f mm | reference-to-STL sample gap %5.2f mm | new gap %5.2f mm\n",
                k,norm(updated[k]-original[k]),ogap[k],ngap[k])
    end
    any(g>12 for g in gaps) && @warn "Some projection gaps >12 mm: inspect registration and scalp region, do not interpret as anatomical agreement"

    csv=joinpath(ROOT,"stage16_realistic_head_candidates.csv")
    export_csv(csv,labels,original,updated,ogap,ngap,changed)
    println("Saved: $csv")
    println("Viewer: both panels use the REALISTIC STL, display only subsampled triangles for speed")
    println("IMPORTANT: new sites were inferred on fsaverage then snapped to STL; this is NOT yet independent STL adaptation")
    center=vec(mean(pool;dims=2))
    stage_viewer(mesh,labels,original,updated,changed,ogap,ngap,center)
    println("Use camera preset buttons; click 'Save screenshot PNG' for an image to compare stages")
end

run()
end # module Stage16RealisticHead
