module PhaseC12PosteriorProfileDiagnostic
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


const C9_FILE = joinpath(ROOT, "phaseC9_AUTOMATIC_PROVISIONAL_landmarks.csv")

function read_c9_ini(path)
    arr,h=readdlm(path,',',Any,'\n';header=true)
    cols=Dict(lowercase(str(v))=>j for (j,v) in enumerate(vec(h)))
    all(haskey(cols,k) for k in ("label","x_mm","y_mm","z_mm","coordinate_frame")) || error("Invalid C9 coordinate CSV")
    for i in axes(arr,1)
        uppercase(str(arr[i,cols["label"]]))=="INI" || continue
        str(arr[i,cols["coordinate_frame"]])=="registered_realistic_stl_mm" || error("C9 coordinate frame mismatch")
        return [number(arr[i,cols[c]]) for c in ("x_mm","y_mm","z_mm")]
    end
    error("C9 file missing INI row")
end

# Feature strength compares posterior Y at a bin against the surface in
# symmetric vertical neighborhood bands (~10-16 mm on either side).
# Positive strength means a local posterior protrusion in the profiled strip.
function profile_features(P,frame; halfwidth=9.0, bin=3.0, quant=0.88)
    ids=[i for i in axes(P,2) if abs(P[1,i]-frame.xmid)<halfwidth &&
         frame.ztop-185<P[3,i]<frame.ztop-65 && P[2,i]<frame.ymid-30]
    prof=zprofile(P,ids;bin=bin,quant=quant,front=false)
    if length(prof)<12
        return (ids=ids,profile=prof,zz=Float64[],yy=Float64[],features=Float64[],valid=Int[],peak=0,reason="insufficient profile bins")
    end
    zz=[v.z for v in prof]
    yy=smooth([v.y for v in prof];radius=1)
    features=fill(NaN,length(prof))
    valid=Int[]
    # limit to lower posterior cranium; ranges are diagnostic, not clinical
    for i in 5:length(prof)-4
        if frame.ztop-169 < zz[i] < frame.ztop-76
            # compare to two upper/lower points roughly 10-16 mm away
            upper=median(yy[i+3:i+4]); lower=median(yy[i-4:i-3])
            features[i]=min(upper-yy[i],lower-yy[i])
            push!(valid,i)
        end
    end
    if isempty(valid)
        return (ids=ids,profile=prof,zz=zz,yy=yy,features=features,valid=valid,peak=0,reason="no bins in search band")
    end
    peak=valid[argmax(features[valid])]
    (ids=ids,profile=prof,zz=zz,yy=yy,features=features,valid=valid,peak=peak,reason="ok")
end

function csv_outputs(rows,old)
    outfile=joinpath(ROOT,"phaseC12_posterior_profile_diagnostics.csv")
    open(outfile,"w") do io
        println(io,"halfwidth_mm,bin_mm,posterior_quantile,profile_bins,roi_vertices,peak_z_mm,peak_y_mm,peak_feature_mm,above_2p5_mm,delta_C9_z_mm,interpretation")
        for r in rows
            @printf(io,"%.2f,%.2f,%.2f,%d,%d,%.5f,%.5f,%.5f,%s,%.5f,%s\n",
                    r.hw,r.bin,r.q,r.bins,r.count,r.z,r.y,r.strength,string(r.strong),abs(r.z-old[3]),r.status)
        end
    end
    strongs=[r for r in rows if r.strong]
    strengths=[r.strength for r in rows if isfinite(r.strength)]
    report=joinpath(ROOT,"phaseC12_posterior_profile_summary.txt")
    open(report,"w") do io
        println(io,"Phase C12: posterior STL contour diagnostic; NOT anatomical inion detection")
        println(io,"C9 INI candidate: $(old)")
        println(io,"Profiles: $(length(rows)); with symmetric local prominence >=2.5 mm: $(length(strongs))")
        if !isempty(strengths)
            println(io,"Peak local prominence range: $(round(minimum(strengths),digits=2)) to $(round(maximum(strengths),digits=2)) mm")
        end
        if !isempty(strongs)
            println(io,"Z coordinates of above-threshold profile peaks: $(join(round.([r.z for r in strongs];digits=2), ", "))")
            println(io,"These are posterior contour extrema, not verified external occipital prominences.")
        else
            println(io,"No evaluated profile produced a strong symmetric local posterior protrusion.")
            println(io,"Inference: do NOT replace C9's fallback with an arbitrary maximum.")
        end
        println(io,"The head may be smoothed or the occipital bony landmark poorly resolved by skin STL.")
        println(io,"No automatic inion is accepted or written as a landmark in this phase.")
    end
    println("Saved: $outfile")
    println("Saved: $report")
end

function view(P,F,rows,baseline,old,frame)
    GLMakie.activate!(inline=false)
    verts=[Point3f(P[1,i],P[2,i],P[3,i]) for i in axes(P,2)]
    tris=[GeometryBasics.TriangleFace{Int32}(f...) for f in F]
    fig=Figure(size=(1580,900),backgroundcolor=:white)
    ax=Axis3(fig[1,1],title="Posterior head | C9 INI is an unverified proxy",
             aspect=:data,azimuth=-pi/2,elevation=0.16)
    mesh!(ax,GeometryBasics.Mesh(verts,tris),color=RGBf(.73,.77,.82),shading=true)
    hidedecorations!(ax);hidespines!(ax)
    scatter!(ax,[Point3f(old...)],color=:magenta,markersize=30)
    if baseline.peak>0
        z=baseline.zz[baseline.peak]; y=baseline.yy[baseline.peak]
        # profile point is a silhouette coordinate; snap to a real full-head vertex
        ids=[i for i in axes(P,2) if abs(P[1,i]-frame.xmid)<9.0 && abs(P[3,i]-z)<5.0]
        if !isempty(ids)
            j=ids[argmin([norm(P[:,i]-[frame.xmid,y,z]) for i in ids])]
            scatter!(ax,[Point3f(P[:,j]...)],color=:orange,markersize=24)
        end
    end
    a2=Axis(fig[1,2],title="Posterior contour: X strip ±9 mm; 3 mm Z bins",
            xlabel="Z position (mm)",ylabel="Posterior Y (mm)")
    if !isempty(baseline.zz)
        lines!(a2,baseline.zz,baseline.yy,color=:navy,linewidth=3)
        scatter!(a2,baseline.zz,baseline.yy,color=:navy,markersize=7)
        if baseline.peak>0
            scatter!(a2,[baseline.zz[baseline.peak]],[baseline.yy[baseline.peak]],color=:orange,markersize=19)
        end
        vlines!(a2,[old[3]],color=:magenta,linestyle=:dash,linewidth=2)
    end
    controls=fig[2,1:2]=GridLayout()
    for (j,(name,az,el)) in enumerate((("Front",pi/2,0.12),("Side",0.0,0.15),
              ("Back",-pi/2,0.12),("Top",pi/2,pi/2-0.03),
              ("Three-quarter",-pi/4,0.28)))
        b=Button(fig,label=name);controls[1,j]=b
        on(b.clicks) do _
            ax.azimuth[]=az;ax.elevation[]=el
        end
    end
    Label(fig[3,1:2],"Magenta = retained C9 proxy | Orange = strongest symmetric contour feature (not anatomical ground truth)",fontsize=15)
    display(fig)
    ACTIVE_VIEW[]=fig
    println("GLMakie display requested.")
end

function run()
    println("\n=== PHASE C12: POSTERIOR CONTOUR / INION DETECTOR DIAGNOSTIC ===")
    for path in (HEAD,REG,C9_FILE)
        isfile(path) || error("Missing input: $path")
    end
    old=read_c9_ini(C9_FILE)
    P,F=cluster_stl(FileIO.load(HEAD),affine(REG))
    frame=estimate_frame(P)
    rows=NamedTuple[]
    baseline=nothing
    for hw in (5.0,9.0,14.0,20.0), bin in (2.5,4.0), q in (0.75,0.88,0.95)
        p=profile_features(P,frame;halfwidth=hw,bin=bin,quant=q)
        # Strong means symmetric protrusion above the heuristic 2.5mm threshold.
        z=p.peak==0 ? NaN : p.zz[p.peak]
        y=p.peak==0 ? NaN : p.yy[p.peak]
        strength=p.peak==0 ? NaN : p.features[p.peak]
        strong=isfinite(strength) && strength>=2.5
        status=p.peak==0 ? "NO_PROFILE_PEAK" : (strong ? "CONTOUR_FEATURE_ONLY" : "WEAK_CONTOUR")
        push!(rows,(hw=hw,bin=bin,q=q,bins=length(p.profile),count=length(p.ids),z=z,y=y,
                    strength=strength,strong=strong,status=status))
        if hw==9.0 && bin==2.5 && q==0.88
            baseline=p
        end
    end
    strongs=[r for r in rows if r.strong]
    @printf("C9 posterior proxy: (%.2f, %.2f, %.2f) mm\n",old...)
    @printf("Profiles evaluated: %d | profiles with >=2.5 mm symmetric prominence: %d\n",length(rows),length(strongs))
    if !isempty(strongs)
        @printf("Above-threshold candidate Z interval: %.2f to %.2f mm\n",
                minimum(r.z for r in strongs),maximum(r.z for r in strongs))
    else
        println("No robust occipital protrusion detected with this family of profiles.")
    end
    println("This experiment does NOT determine the anatomical inion or accept a new landmark.")
    csv_outputs(rows,old)
    view(P,F,rows,baseline,old,frame)
    nothing
end
end
Base.invokelatest(PhaseC12PosteriorProfileDiagnostic.run)
