module PhaseC10AutomaticLandmarkStability
using FileIO, MeshIO, GeometryBasics, GLMakie
using NearestNeighbors, TOML, Statistics, LinearAlgebra, Printf, DelimitedFiles
const ROOT = @__DIR__
const HEAD = joinpath(ROOT,"head_model","realistic_head.stl")
const REG = joinpath(ROOT,"registration_scalp_refined.toml")
const C7_FILE = joinpath(ROOT,"phaseC7_landmark_candidates.csv")
const VOXEL = 2.5
const C9_FILE = joinpath(ROOT,"phaseC9_AUTOMATIC_PROVISIONAL_landmarks.csv")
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


function read_c9(path)
    arr,h=readdlm(path,',',Any,'\n';header=true)
    cols=Dict(lowercase(str(v))=>j for (j,v) in enumerate(vec(h)))
    all(haskey(cols,k) for k in ("label","x_mm","y_mm","z_mm","coordinate_frame","independent","verified")) || error("Invalid C9 header")
    out=Dict{String,Vector{Float64}}()
    for i in axes(arr,1)
        k=uppercase(str(arr[i,cols["label"]]))
        k in LANDMARKS || continue
        str(arr[i,cols["coordinate_frame"]])=="registered_realistic_stl_mm" || error("C9 coordinate frame mismatch")
        lowercase(str(arr[i,cols["independent"]]))=="false" || error("C9 is not independent reference data")
        lowercase(str(arr[i,cols["verified"]]))=="false" || error("C9 should not be labelled verified")
        out[k]=[number(arr[i,cols[c]]) for c in ("x_mm","y_mm","z_mm")]
    end
    all(haskey(out,k) for k in LANDMARKS) || error("C9 requires all four landmark candidates")
    out
end

function detect(P,kd,frame,old)
    [refine_nas(P,kd,frame,old["NAS"]),
     refine_ear(P,kd,frame,old["LPA"],"LPA"),
     refine_ear(P,kd,frame,old["RPA"],"RPA"),
     refine_ini(P,kd,frame,old["INI"])]
end

function show_view(P,F,baseline,scenario_pts)
    GLMakie.activate!(inline=false)
    fig=Figure(size=(1460,900),backgroundcolor=:white)
    ax=Axis3(fig[1,1],title="Phase C10 | automatic landmark stability (not anatomical accuracy)",aspect=:data,azimuth=pi/4,elevation=0.25)
    points=[Point3f(P[1,i],P[2,i],P[3,i]) for i in axes(P,2)]
    triangles=[GeometryBasics.TriangleFace{Int32}(f...) for f in F]
    mesh!(ax,GeometryBasics.Mesh(points,triangles),color=RGBf(.72,.76,.81),shading=true)
    hidedecorations!(ax);hidespines!(ax)
    basepts=[Point3f(baseline[k]...) for k in LANDMARKS]
    scatter!(ax,basepts,color=:limegreen,markersize=27)
    labels=text!(ax,basepts,text=[k*" C9" for k in LANDMARKS],fontsize=18,color=:black)
    all_pts=Point3f[]
    for label in LANDMARKS, p in scenario_pts[label]
        push!(all_pts,Point3f(p...))
    end
    show_perturbed=Observable(true)
    scatter!(ax,all_pts,color=:orange,markersize=11,visible=show_perturbed)
    controls=fig[2,1]=GridLayout()
    presets=(("Front",pi/2,0.12),("Side",0.,0.15),("Back",-pi/2,0.12),
             ("Top",pi/2,pi/2-0.03),("Three-quarter",pi/4,0.30))
    for (j,(name,az,el)) in enumerate(presets)
        b=Button(fig,label=name);controls[1,j]=b
        on(b.clicks) do _
            ax.azimuth[]=az;ax.elevation[]=el
        end
    end
    toggle=Button(fig,label="Toggle perturbations");controls[1,6]=toggle
    on(toggle.clicks) do _
        show_perturbed[]=!show_perturbed[]
    end
    togglelabels=Button(fig,label="Toggle labels");controls[1,7]=togglelabels
    on(togglelabels.clicks) do _
        labels.visible[]=!labels.visible[]
    end
    Label(fig[3,1],"Green = C9 baseline | Orange = automatic results under shifted center estimates | Provisional geometry only",fontsize=14)
    display(fig)
    ACTIVE_VIEW[]=fig
    println("GLMakie display requested.")
end

function run()
    println("\n=== PHASE C10: AUTOMATIC LANDMARK CENTER-SENSITIVITY AUDIT ===")
    for path in (HEAD,REG,C7_FILE,C9_FILE)
        isfile(path) || error("Missing input: $path")
    end
    old=read_c7(C7_FILE)
    baseline=read_c9(C9_FILE)
    P,F=cluster_stl(FileIO.load(HEAD),affine(REG))
    frame=estimate_frame(P)
    kd=KDTree(P)
    # Perturb just the algorithm's computed center (x/y), not the mesh or actual measurements.
    offsets=((-4.,-4.),(-4.,0.),(-4.,4.),(0.,-4.),(0.,0.),(0.,4.),(4.,-4.),(4.,0.),(4.,4.))
    results=NamedTuple[]
    traces=Dict(k=>Vector{Vector{Float64}}() for k in LANDMARKS)
    for (dx,dy) in offsets
        varied=merge(frame,(xmid=frame.xmid+dx,ymid=frame.ymid+dy))
        detected=detect(P,kd,varied,old)
        for r in detected
            d=norm(r.p-baseline[r.label])
            push!(results,(label=r.label,dx=dx,dy=dy,p=r.p,d=d,method=r.method,fallback=r.fallback))
            push!(traces[r.label],r.p)
        end
    end
    # Verify the original center estimates exactly reproduce the C9 file.
    center=[r for r in results if r.dx==0 && r.dy==0]
    for r in center
        if r.d>0.02
            error("Central reconstruction of $(r.label) differs by $(round(r.d,digits=3)) mm from C9; do not compare until code/version matches")
        end
    end
    path=joinpath(ROOT,"phaseC10_landmark_center_sensitivity.csv")
    open(path,"w") do io
        println(io,"label,xcenter_offset_mm,ycenter_offset_mm,x_mm,y_mm,z_mm,shift_from_C9_mm,method,fallback_to_C7,coordinate_frame,independent,verified")
        for r in results
            @printf(io,"%s,%.1f,%.1f,%.5f,%.5f,%.5f,%.4f,%s,%s,registered_realistic_stl_mm,false,false\n",
                    r.label,r.dx,r.dy,r.p...,r.d,r.method,string(r.fallback))
        end
    end
    report=joinpath(ROOT,"phaseC10_landmark_center_sensitivity_summary.txt")
    open(report,"w") do io
        println(io,"Phase C10 automatic landmark center-sensitivity audit")
        println(io,"Original C9 candidates are all LOW geometric confidence. Inion was a C7 fallback.")
        println(io,"Perturbation: +/-4 mm x/y algorithm center estimates; unchanged STL, unchanged registration.")
        println(io,"This is parameter sensitivity, NOT independent anatomical validation or other-head robustness.")
        for label in LANDMARKS
            group=[r for r in results if r.label==label]
            distances=[r.d for r in group]
            n_fallback=count(r->r.fallback,group)
            distinct=length(unique(r.method for r in group))
            @printf(io,"%s: median_shift_mm=%.3f, max_shift_mm=%.3f, fallback_runs=%d/9, distinct_methods=%d\n",
                    label,median(distances),maximum(distances),n_fallback,distinct)
        end
        println(io,"No landmarks, electrodes or registration were replaced.")
    end
    for label in LANDMARKS
        group=[r for r in results if r.label==label]
        distances=[r.d for r in group]
        n_fallback=count(r->r.fallback,group)
        @printf("  %-3s | median C9 shift %6.2f mm | max %6.2f mm | fallback %d/9 | distinct methods %d\n",
                label,median(distances),maximum(distances),n_fallback,length(unique(r.method for r in group)))
    end
    println("Saved: $path")
    println("Saved: $report")
    println("All outputs describe sensitivity to center assumptions, NOT landmark error or clinical validation.")
    show_view(P,F,baseline,traces)
    nothing
end
end
Base.invokelatest(PhaseC10AutomaticLandmarkStability.run)
