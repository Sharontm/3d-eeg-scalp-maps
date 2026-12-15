module PhaseC9AutomaticLandmarkRefinement
using FileIO, MeshIO, GeometryBasics, GLMakie
using NearestNeighbors, TOML, Statistics, LinearAlgebra, Printf, DelimitedFiles
const ROOT = @__DIR__
const HEAD = joinpath(ROOT,"head_model","realistic_head.stl")
const REG = joinpath(ROOT,"registration_scalp_refined.toml")
const C7_FILE = joinpath(ROOT,"phaseC7_landmark_candidates.csv")
const VOXEL = 2.5
const ACTIVE_VIEW = Ref{Any}(nothing)
const LANDMARKS = ("NAS","LPA","RPA","INI")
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


str(x)=strip(string(x))
number(x)=x isa Number ? Float64(x) : parse(Float64,str(x))
function read_c7(path)
    arr,h=readdlm(path,',',Any,'\n';header=true)
    cols=Dict(lowercase(str(v))=>j for (j,v) in enumerate(vec(h)))
    all(haskey(cols,k) for k in ("label","x_mm","y_mm","z_mm","coordinate_frame","independent")) || error("Invalid C7 header")
    out=Dict{String,Vector{Float64}}()
    for i in axes(arr,1)
        k=uppercase(str(arr[i,cols["label"]]))
        k in (LANDMARKS...,"CROWN_PROXY") || continue
        str(arr[i,cols["coordinate_frame"]])=="registered_realistic_stl_mm" || error("C7 frame mismatch")
        lowercase(str(arr[i,cols["independent"]]))=="false" || error("C7 file must be unverified")
        out[k]=[number(arr[i,cols[c]]) for c in ("x_mm","y_mm","z_mm")]
    end
    all(haskey(out,k) for k in LANDMARKS) || error("C7 must contain NAS/LPA/RPA/INI")
    out
end

# Robust statistical surface profiles. Bin along z, extract the FRONTMOST or
# BACKMOST surface percentile to avoid unstable single-vertex extrema.
function zprofile(P,indices; bin=3.0,quant=0.90,front=true)
    groups=Dict{Int,Vector{Int}}()
    for i in indices
        b=floor(Int,P[3,i]/bin)
        push!(get!(groups,b,Int[]),i)
    end
    result=NamedTuple[]
    for b in sort(collect(Base.keys(groups)))
        ids=groups[b]
        length(ids)>=5 || continue
        y=[P[2,i] for i in ids]
        threshold=front ? quantile(y,quant) : quantile(y,1-quant)
        best=[i for i in ids if (front ? P[2,i]>=threshold : P[2,i]<=threshold)]
        push!(result,(z=median(P[3,ids]), y=median(P[2,best]),count=length(ids)))
    end
    result
end
function smooth(values; radius=2)
    [median(values[max(1,i-radius):min(length(values),i+radius)]) for i in eachindex(values)]
end
function snap_roi(P,kd,target,roi)
    if isempty(roi)
        i,d=nn(kd,target)
        return Vector{Float64}(P[:,i]),Float64(d)
    end
    j=roi[argmin([sum(abs2,P[:,i]-target) for i in roi])]
    Vector{Float64}(P[:,j]),norm(P[:,j]-target)
end
function result(label,p,method,feature,quality,roi_count,fallback,notes)
    (label=label,p=p,method=method,feature_mm=Float64(feature),quality=quality,
     roi_count=roi_count,fallback=fallback,notes=notes)
end

# Nasion is a concavity at the forehead-to-nose bridge, not the most forward
# central vertex. Detect a front-profile local inward indentation with a
# prominence computed relative to higher and lower bins.
function refine_nas(P,kd,frame,old)
    ztop=frame.ztop; xm=frame.xmid
    ids=[i for i in axes(P,2) if abs(P[1,i]-xm)<8 && ztop-155<P[3,i]<ztop-48 && P[2,i]>frame.ymid+28]
    prof=zprofile(P,ids;bin=3.,quant=0.88,front=true)
    if length(prof)<12
        return result("NAS",old,"C7_FALLBACK",0.,"LOW",length(ids),true,"Insufficient midline face profile")
    end
    zz=[v.z for v in prof]; yy=smooth([v.y for v in prof];radius=1)
    candidates=NamedTuple[]
    for i in 5:length(prof)-4
        # neighboring 12-24 mm bands. Both sides must protrude anteriorly
        # relative to the putative dip; otherwise it is not a nasion-like groove.
        hi=yy[min(length(yy),i+5)]
        lo=yy[max(1,i-5)]
        dip=min(hi-yy[i],lo-yy[i])
        if ztop-135<zz[i]<ztop-62 && dip>0
            push!(candidates,(i=i,feature=dip))
        end
    end
    if isempty(candidates)
        return result("NAS",old,"C7_FALLBACK",0.,"LOW",length(ids),true,"No bilateral front-profile indentation")
    end
    best=candidates[argmax([v.feature for v in candidates])]
    # Require >= 2.5 mm inward signal in smoothed front silhouette.
    if best.feature<2.5
        return result("NAS",old,"C7_FALLBACK",best.feature,"LOW",length(ids),true,"Indentation below 2.5 mm geometric confidence gate")
    end
    roi=[i for i in ids if abs(P[3,i]-zz[best.i])<5. && abs(P[1,i]-xm)<5.]
    point,gap=snap_roi(P,kd,[xm,yy[best.i],zz[best.i]],roi)
    return result("NAS",point,"MIDSAGITTAL_CONCAVITY",best.feature,
                  best.feature>=5 ? "MODERATE_GEOMETRIC" : "LOW",length(ids),false,
                  "Profile dip; possible glabellar/nasal-root confusion; ROI snap $(round(gap,digits=2)) mm")
end

# Approximate anterior margin of pinna by looking for a side patch immediately
# FORWARD of the C7 outer-ear extremum, rather than choosing maximum |X|.
# This remains an ear-region proxy: the true preauricular point requires a
# tragus/external-meatus reference that an STL may not encode reliably.
function refine_ear(P,kd,frame,old,label)
    sign=label=="LPA" ? -1.0 : 1.0
    xm=frame.xmid; z0=old[3]; y0=old[2]
    # Tragus is typically anterior relative to the outermost auricle.
    # Bound a near-ear surface slab around the C7 ear landmark.
    ids=[i for i in axes(P,2) if sign*(P[1,i]-xm)>57 &&
        sign*(P[1,i]-xm)<104 && abs(P[3,i]-z0)<22 && y0-9<P[2,i]<y0+27]
    if length(ids)<40
        return result(label,old,"C7_FALLBACK",0.,"LOW",length(ids),true,"Not enough ear-adjacent mesh samples")
    end
    # Select anterior subregion from top 35% Y, then favor the inner-facing
    # edge of that subregion. Avoid snapping onto the middle of the pinna.
    ant=quantile(P[2,ids],0.65)
    fwd=[i for i in ids if P[2,i]>=ant && abs(P[3,i]-z0)<13]
    if length(fwd)<15
        return result(label,old,"C7_FALLBACK",0.,"LOW",length(ids),true,"Anterior ear patch too small")
    end
    lateral=[sign*(P[1,i]-xm) for i in fwd]
    # Inner quartile of the anterior patch points toward the temple.
    targetx=quantile(lateral,0.30)
    group=[i for i in fwd if abs(sign*(P[1,i]-xm)-targetx)<3.5]
    if length(group)<5
        return result(label,old,"C7_FALLBACK",0.,"LOW",length(ids),true,"No stable anterior medial auricular patch")
    end
    target=[xm+sign*median([sign*(P[1,i]-xm) for i in group]),
            median(P[2,group]),median(P[3,group])]
    point,gap=snap_roi(P,kd,target,group)
    shift=norm(point-old)
    # Large shifts imply an ambiguous ear-vs-temple surface. Preserve C7.
    if shift>28 || point[2]<old[2]+2
        return result(label,old,"C7_FALLBACK",shift,"LOW",length(ids),true,
                      "Ear patch did not give a constrained anterior alternative")
    end
    result(label,point,"ANTERIOR_EAR_PATCH",shift,"LOW",length(ids),false,
           "Ear-area guess, NOT canal/tragus identification; snap $(round(gap,digits=2)) mm")
end

# Posterior occipital contour: find convex bulge relative to smoothed trend
# at lower posterior scalp. Lack of a distinct bump triggers a fallback.
function refine_ini(P,kd,frame,old)
    ztop=frame.ztop;xm=frame.xmid
    ids=[i for i in axes(P,2) if abs(P[1,i]-xm)<9 &&
         ztop-175<P[3,i]<ztop-80 && P[2,i]<frame.ymid-36]
    prof=zprofile(P,ids;bin=3.,quant=0.88,front=false)
    if length(prof)<10
        return result("INI",old,"C7_FALLBACK",0.,"LOW",length(ids),true,"Insufficient posterior midsagittal profile")
    end
    zz=[v.z for v in prof]; yy=smooth([v.y for v in prof];radius=1)
    candidates=NamedTuple[]
    for i in 5:length(prof)-4
        # Negative Y prominence, relative to points above and below.
        bulge=min(yy[i+4]-yy[i], yy[i-4]-yy[i])
        if ztop-163<zz[i]<ztop-85 && bulge>0
            push!(candidates,(i=i,feature=bulge))
        end
    end
    if isempty(candidates)
        return result("INI",old,"C7_FALLBACK",0.,"LOW",length(ids),true,"No isolated occipital profile bulge")
    end
    best=candidates[argmax([v.feature for v in candidates])]
    if best.feature<2.5
        return result("INI",old,"C7_FALLBACK",best.feature,"LOW",length(ids),true,"Occipital bulge weak")
    end
    roi=[i for i in ids if abs(P[3,i]-zz[best.i])<5 && abs(P[1,i]-xm)<5]
    point,gap=snap_roi(P,kd,[xm,yy[best.i],zz[best.i]],roi)
    shift=norm(point-old)
    if shift>40
        return result("INI",old,"C7_FALLBACK",shift,"LOW",length(ids),true,"Occipital alternative differs too strongly from C7")
    end
    result("INI",point,"POSTERIOR_PROFILE_BULGE",best.feature,"LOW",length(ids),false,
           "Occipital prominence proxy, not verified inion; snap $(round(gap,digits=2)) mm")
end

function output(rows,old)
    path=joinpath(ROOT,"phaseC9_AUTOMATIC_PROVISIONAL_landmarks.csv")
    open(path,"w") do io
        println(io,"label,x_mm,y_mm,z_mm,coordinate_frame,source,independent,verified,method,feature_mm,geometric_quality,fallback_to_C7,delta_C7_mm,roi_count,notes")
        for r in rows
            @printf(io,"%s,%.5f,%.5f,%.5f,registered_realistic_stl_mm,AUTOMATIC_STL_GEOMETRY,false,false,%s,%.3f,%s,%s,%.3f,%d,%s\n",
                    r.label,r.p...,r.method,r.feature_mm,r.quality,string(r.fallback),norm(r.p-old[r.label]),r.roi_count,replace(r.notes,","=>";"))
        end
    end
    report=joinpath(ROOT,"phaseC9_automatic_landmark_audit.txt")
    open(report,"w") do io
        println(io,"Phase C9: fully automatic provisional STL landmark refinement")
        println(io,"Axis convention: +Y front, -Y back, +Z superior, -X left")
        println(io,"This algorithm does not establish true nasion, tragus/preauricular landmarks, or inion.")
        println(io,"The ROI ranges and detection thresholds are heuristics tuned for this registered STL coordinate system.")
        println(io,"No independent anatomical ground truth or transfer to a different head was evaluated.")
        for r in rows
            println(io,"$(r.label): $(r.p), method=$(r.method), feature=$(round(r.feature_mm,digits=2)) mm, quality=$(r.quality), fallback=$(r.fallback), delta_C7=$(round(norm(r.p-old[r.label]),digits=2)) mm, $(r.notes)")
        end
        println(io,"28-channel montage unmodified. Do NOT label any output independent=true.")
    end
    println("Saved: $path")
    println("Saved: $report")
end

function view(P,F,rows,old)
    GLMakie.activate!(inline=false)
    verts=[Point3f(P[1,i],P[2,i],P[3,i]) for i in axes(P,2)]
    tris=[GeometryBasics.TriangleFace{Int32}(f...) for f in F]
    fig=Figure(size=(1460,900),backgroundcolor=:white)
    ax=Axis3(fig[1,1],title="Phase C9 | automatic STL landmark candidates (NOT verified anatomy)",
             aspect=:data,azimuth=pi/4,elevation=0.25)
    mesh!(ax,GeometryBasics.Mesh(verts,tris),color=RGBf(.72,.76,.81),shading=true)
    hidedecorations!(ax);hidespines!(ax)
    pts=[Point3f(r.p...) for r in rows]
    originals=[Point3f(old[r.label]...) for r in rows]
    scatter!(ax,pts,color=:limegreen,markersize=26)
    labels=text!(ax,pts,text=[r.label*" C9?" for r in rows],fontsize=18,color=:black)
    showold=Observable(true)
    scatter!(ax,originals,color=:magenta,marker=:diamond,markersize=19,visible=showold)
    seg=Point3f[]
    for r in rows
        push!(seg,Point3f(old[r.label]...)); push!(seg,Point3f(r.p...))
    end
    linesegments!(ax,seg,color=:orange,linewidth=3,visible=showold)
    controls=fig[2,1]=GridLayout()
    presets=(("Front",pi/2,0.12),("Side",0.,0.15),("Back",-pi/2,0.12),
             ("Top",pi/2,pi/2-0.03),("Three-quarter",pi/4,0.30))
    for (j,(name,az,el)) in enumerate(presets)
        b=Button(fig,label=name);controls[1,j]=b
        on(b.clicks) do _
            ax.azimuth[]=az;ax.elevation[]=el
        end
    end
    b=Button(fig,label="Toggle C7 comparison");controls[1,6]=b
    on(b.clicks) do _
        showold[]=!showold[]
    end
    b2=Button(fig,label="Toggle labels");controls[1,7]=b2
    on(b2.clicks) do _
        labels.visible[]=!labels.visible[]
    end
    Label(fig[3,1],"Green = automatic C9 candidate | Magenta = C7 | Orange = change | All positions provisional",fontsize=14)
    display(fig)
    ACTIVE_VIEW[]=fig
    println("GLMakie display requested.")
    fig
end

function run()
    println("\n=== PHASE C9: AUTOMATIC STL LANDMARK REFINEMENT ===")
    for path in (HEAD,REG,C7_FILE)
        isfile(path) || error("Missing input: $path")
    end
    old=read_c7(C7_FILE)
    P,F=cluster_stl(FileIO.load(HEAD),affine(REG))
    frame=estimate_frame(P)
    kd=KDTree(P)
    rows=[refine_nas(P,kd,frame,old["NAS"]),
          refine_ear(P,kd,frame,old["LPA"],"LPA"),
          refine_ear(P,kd,frame,old["RPA"],"RPA"),
          refine_ini(P,kd,frame,old["INI"])]
    for r in rows
        @printf("  %-3s (%.2f,%.2f,%.2f) mm | %-27s | feature %.2f mm | vs C7 %.2f mm | %-20s | fallback %s\n",
                r.label,r.p...,r.method,r.feature_mm,norm(r.p-old[r.label]),r.quality,string(r.fallback))
    end
    output(rows,old)
    println("NOTE: Algorithmic geometry is NOT independent verification. C9 does not recompute the 28 electrodes.")
    view(P,F,rows,old)
    nothing
end
end
Base.invokelatest(PhaseC9AutomaticLandmarkRefinement.run)
