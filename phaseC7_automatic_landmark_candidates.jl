module PhaseC7AutomaticLandmarkCandidates
using FileIO, MeshIO, GeometryBasics, GLMakie
using NearestNeighbors, TOML, Statistics, LinearAlgebra, Printf

const ROOT = @__DIR__
const HEAD = joinpath(ROOT, "head_model", "realistic_head.stl")
const REG = joinpath(ROOT, "registration_scalp_refined.toml")
const VOXEL = 2.5
const ACTIVE_VIEW = Ref{Any}(nothing)

function affine(path)
    t = TOML.parsefile(path)
    rows = t["affine_4x4_rows"]
    length(rows) == 4 && all(length(r) == 4 for r in rows) || error("Expected four affine rows")
    A = [Float64(rows[i][j]) for i in 1:4, j in 1:4]
    isapprox(A[4,:], [0.0,0.0,0.0,1.0]; atol=1e-5) || error("Invalid 4x4 affine")
    A
end

function transformed(p,A)
    x,y,z = Float64(p[1]),Float64(p[2]),Float64(p[3])
    [A[1,1]*x+A[1,2]*y+A[1,3]*z+A[1,4],
     A[2,1]*x+A[2,2]*y+A[2,3]*z+A[2,4],
     A[3,1]*x+A[3,2]*y+A[3,3]*z+A[3,4]]
end

# Voxel representation is strictly for interactive display and geometric search.
function cluster_stl(mesh,A; voxel=VOXEL)
    raw=GeometryBasics.coordinates(mesh)
    faces=GeometryBasics.faces(mesh)
    sums=Vector{Vector{Float64}}()
    counts=Int[]
    lookup=Dict{NTuple{3,Int32},Int32}()
    ix=Vector{Int32}(undef,length(raw))
    println("Clustering $(length(raw)) registered STL coordinate entries ($voxel mm voxels) ...")
    for i in eachindex(raw)
        q=transformed(raw[i],A)
        key=(Int32(floor(q[1]/voxel)),Int32(floor(q[2]/voxel)),Int32(floor(q[3]/voxel)))
        j=get(lookup,key,Int32(0))
        if j==0
            push!(sums,q);push!(counts,1)
            j=Int32(length(sums));lookup[key]=j
        else
            sums[Int(j)].+=q
            counts[Int(j)]+=1
        end
        ix[i]=j
    end
    P=hcat((sums[i]./counts[i] for i in eachindex(sums))...)
    F=NTuple{3,Int32}[]
    seen=Set{NTuple{3,Int32}}()
    for f in faces
        length(f)==3 || continue
        a,b,c=ix[f[1]],ix[f[2]],ix[f[3]]
        (a==b||b==c||a==c) && continue
        s=sort(Int32[a,b,c]); sig=(s[1],s[2],s[3])
        sig in seen && continue
        push!(seen,sig);push!(F,(a,b,c))
    end
    @printf("Working representation: %d vertices; %d triangles\n",size(P,2),length(F))
    P,F
end

# Using a robust skull cross-section avoids shoulders, nose tip and neck
# dominating the head geometry frame. This assumes XYZ is already anterior +Y,
# posterior -Y, crown +Z, left -X, right +X (as in prior phases).
function estimate_frame(P)
    ztop=maximum(@view P[3,:])
    zlo=ztop-100.0
    zhi=ztop-35.0
    head=[i for i in axes(P,2) if zlo<=P[3,i]<=zhi && abs(P[1,i])<120]
    length(head)>500 || error("Not enough vertices in upper head; inspect registration, axis units")
    xmid=(quantile(P[1,head],0.05)+quantile(P[1,head],0.95))/2
    ymin=quantile(P[2,head],0.02)
    ymax=quantile(P[2,head],0.98)
    ymid=(ymin+ymax)/2
    println("Head frame assumptions: +Y=front, -Y=back, +Z=up, -X=left")
    @printf("Crown Z %.2f mm | reference X center %.2f | upper-head Y center %.2f\n",ztop,xmid,ymid)
    (ztop=ztop,xmid=xmid,ymid=ymid,yfront=ymax,yback=ymin)
end

# Each geometric proxy comes from a stated region of interest. Avoid declaring
# the extremal points to be anatomy. A midpoint of near-extreme ROI surface
# points is more stable than selecting one noisy mesh vertex.
function candidate(P, label, inds, selector; edge_fraction=0.07, rationale="")
    length(inds)>=20 || return nothing
    vals=[selector(P[:,i]) for i in inds]
    vmax=maximum(vals)
    vmin=minimum(vals)
    band=max((vmax-vmin)*edge_fraction,1.2)
    group=[inds[j] for j in eachindex(inds) if vals[j]>=vmax-band]
    isempty(group) && return nothing
    # Median XYZ of near-optimal candidates, projected to nearest ROI vertex.
    center=[median(P[k,group]) for k in 1:3]
    near=group[argmin([sum(abs2,P[:,i]-center) for i in group])]
    (label=label,p=Vector{Float64}(P[:,near]),roi_count=length(inds),
     near_count=length(group),spread=maximum([norm(P[:,i]-P[:,near]) for i in group]),
     rationale=rationale)
end

function infer_proxies(P, frame)
    z=frame.ztop;xm=frame.xmid;ym=frame.ymid
    n=size(P,2)
    # The frontal midline ridge at brow/bridge height is a NAS *candidate*.
    # Nasion requires a true nose-root concavity detector to be anatomical.
    nas_roi=[i for i in 1:n if abs(P[1,i]-xm)<10 && z-125<P[3,i]<z-65 && P[2,i]>ym+35]
    nas=candidate(P,"NAS",nas_roi,p->p[2];rationale="anterior midline brow-region proxy; NOT nasion identification")

    # Preauricular points are just ANTERIOR to the external ear canal. The ROI
    # heuristics below find lateral/front side patches and do not see the canal.
    ear_zlo=z-155;ear_zhi=z-100
    left_roi=[i for i in 1:n if ear_zlo<P[3,i]<ear_zhi && ym-40<P[2,i]<ym+32 && P[1,i]<xm-48]
    right_roi=[i for i in 1:n if ear_zlo<P[3,i]<ear_zhi && ym-40<P[2,i]<ym+32 && P[1,i]>xm+48]
    lpa=candidate(P,"LPA",left_roi,p->-p[1];rationale="outer left ear-region extremity; NOT preauricular point")
    rpa=candidate(P,"RPA",right_roi,p->p[1];rationale="outer right ear-region extremity; NOT preauricular point")

    # Posterior head curve near low occiput. Inion is a specific palpable
    # bony prominence and cannot be established from extremal Y alone.
    ini_roi=[i for i in 1:n if abs(P[1,i]-xm)<14 && z-155<P[3,i]<z-85 && P[2,i]<ym-38]
    ini=candidate(P,"INI",ini_roi,p->-p[2];rationale="posterior midline occipital proxy; NOT inion")

    # Crown is geometry-defined, not a head landmark proof.
    crown_roi=[i for i in 1:n if abs(P[1,i]-xm)<20 && abs(P[2,i]-ym)<65 && P[3,i]>z-15]
    crown=candidate(P,"CROWN_PROXY",crown_roi,p->p[3];rationale="highest nearby crown vertex")
    [q for q in (nas,lpa,rpa,ini,crown) if q!==nothing],
    Dict("NAS"=>length(nas_roi),"LPA"=>length(left_roi),"RPA"=>length(right_roi),
         "INI"=>length(ini_roi),"CROWN_PROXY"=>length(crown_roi))
end

function quality_report(proxies,roi_counts,frame)
    dict=Dict(q.label=>q.p for q in proxies)
    issues=String[]
    for lab in ("NAS","LPA","RPA","INI","CROWN_PROXY")
        if !haskey(dict,lab)
            push!(issues,"No candidate for $lab (ROI size $(roi_counts[lab]))")
        end
    end
    if all(haskey(dict,k) for k in ("LPA","RPA"))
        left,right=dict["LPA"],dict["RPA"]
        left[1]<frame.xmid<right[1] || push!(issues,"LPA/RPA x-order is inconsistent")
        @printf("Ear-side proxy width (Euclidean): %.2f mm\n",norm(left-right))
        @printf("Ear proxy asymmetry: AP %.2f mm, height %.2f mm\n",abs(left[2]-right[2]),abs(left[3]-right[3]))
    end
    if all(haskey(dict,k) for k in ("NAS","INI"))
        dict["NAS"][2]>dict["INI"][2] || push!(issues,"NAS/INI front-back order inconsistent")
    end
    for q in proxies
        q.spread>18 && push!(issues,"$(q.label) near-extreme region has >18 mm spread (ambiguous)")
    end
    println("Candidate-set issues: ", isempty(issues) ? "none by simple coordinate tests" : join(issues,"; "))
    println("Simple geometric checks are NOT an anatomical-validation pass.")
    issues
end

function write_outputs(proxies,roi_counts,issues,frame)
    csv=joinpath(ROOT,"phaseC7_landmark_candidates.csv")
    open(csv,"w") do io
        println(io,"label,x_mm,y_mm,z_mm,coordinate_frame,source,independent,roi_vertices,near_extremum_vertices,ambiguity_spread_mm,description")
        for q in proxies
            @printf(io,"%s,%.5f,%.5f,%.5f,registered_realistic_stl_mm,AUTOMATIC_GEOMETRY_PROXY,false,%d,%d,%.4f,%s\n",
                    q.label,q.p...,q.roi_count,q.near_count,q.spread,q.rationale)
        end
    end
    report=joinpath(ROOT,"phaseC7_landmark_audit.txt")
    open(report,"w") do io
        println(io,"PHASE C7 — geometric proxies only; NOT anatomical landmarks")
        println(io,"Input model: ",HEAD)
        println(io,"Registration: ",REG)
        println(io,"Voxel size: ",VOXEL," mm")
        println(io,"Axis assumption: +Y anterior, +Z up, -X left")
        println(io,"Crown height (mm): ",frame.ztop)
        for k in ("NAS","INI","LPA","RPA","CROWN_PROXY")
            println(io,"$k ROI count: ",roi_counts[k])
        end
        for q in proxies
            println(io,"$(q.label): xyz=$(q.p), spread=$(round(q.spread,digits=2)) mm; $(q.rationale)")
        end
        println(io,"Geometric warnings: ",isempty(issues) ? "none under basic checks" : join(issues,"; "))
        println(io,"None of these values may be used as independent anatomical ground truth.")
        println(io,"No files B7, C5, C6, or target_landmarks.csv were modified.")
    end
    println("Saved: $csv")
    println("Saved: $report")
end

function show_view(P,F,proxies)
    GLMakie.activate!(inline=false)
    verts=[Point3f(P[1,i],P[2,i],P[3,i]) for i in axes(P,2)]
    tris=[GeometryBasics.TriangleFace{Int32}(f...) for f in F]
    fig=Figure(size=(1460,900),backgroundcolor=:white)
    ax=Axis3(fig[1,1],title="Phase C7 | automatic STL geometric proxies (NOT verified landmarks)",
             aspect=:data,azimuth=pi/4,elevation=0.25)
    mesh!(ax,GeometryBasics.Mesh(verts,tris),color=RGBf(.72,.76,.81),shading=true)
    hidedecorations!(ax);hidespines!(ax)
    pts=[Point3f(q.p...) for q in proxies]
    colors=[q.label=="NAS" ? :limegreen : q.label=="INI" ? :purple :
            q.label=="CROWN_PROXY" ? :gold : :magenta for q in proxies]
    scatter!(ax,pts,color=colors,markersize=24)
    labels=text!(ax,pts,text=[q.label*"?" for q in proxies],fontsize=18,color=:black)
    controls=fig[2,1]=GridLayout()
    presets=(("Front",pi/2,0.12),("Side",0.,0.15),("Back",-pi/2,0.12),
             ("Top",pi/2,pi/2-0.03),("Three-quarter",pi/4,0.30))
    for (j,(name,az,el)) in enumerate(presets)
        b=Button(fig,label=name);controls[1,j]=b
        on(b.clicks) do _
            ax.azimuth[]=az;ax.elevation[]=el
        end
    end
    toggle=Button(fig,label="Toggle labels");controls[1,6]=toggle
    on(toggle.clicks) do _
        labels.visible[]=!labels.visible[]
    end
    Label(fig[3,1],"Green NAS? · Purple INI? · Magenta LPA?/RPA? · Gold crown | All are unverified geometric proxies",fontsize=14)
    # Let GLMakie choose its native GLFW window rather than manually
    # allocating a Screen. Explicit Screen allocation can lead to hidden
    # windows or display conflicts in some VS Code/macOS sessions.
    display(fig)

    # Retain this figure within the module; avoid dynamically created Main globals.
    ACTIVE_VIEW[] = fig
    println("GLMakie display requested. Switch to the Julia/Makie window on macOS.")
    fig
end

function run()
    println("\n=== PHASE C7: AUTOMATIC HEAD GEOMETRY LANDMARK CANDIDATES ===")
    for path in (HEAD,REG)
        isfile(path) || error("Missing input: $path")
    end
    println("Using HEAD-SPECIFIC existing registration (not valid for another mesh).")
    P,F=cluster_stl(FileIO.load(HEAD),affine(REG))
    frame=estimate_frame(P)
    proxies,counts=infer_proxies(P,frame)
    for q in proxies
        @printf("  %-11s xyz (%8.2f,%8.2f,%8.2f) mm | ROI %d | near-opt %d | ambiguity spread %.2f mm\n",
                q.label,q.p...,q.roi_count,q.near_count,q.spread)
    end
    issues=quality_report(proxies,counts,frame)
    write_outputs(proxies,counts,issues,frame)
    println("WARNING: nasal bridge, external ears and posterior prominence cannot be labelled")
    println("         as anatomical NAS/LPA/RPA/INI solely from these extrema.")
    println("WARNING: no independent validation or 28-channel modification is performed.")
    show_view(P,F,proxies)
    nothing
end

end # module

# Julia 1.12: invokelatest avoids a world-age warning when repeatedly including.
Base.invokelatest(PhaseC7AutomaticLandmarkCandidates.run)
