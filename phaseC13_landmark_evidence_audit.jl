module PhaseC13LandmarkEvidenceAudit
using FileIO, MeshIO, GeometryBasics, GLMakie
using TOML, Statistics, LinearAlgebra, Printf, DelimitedFiles
const ROOT = @__DIR__
const HEAD = joinpath(ROOT,"head_model","realistic_head.stl")
const REG = joinpath(ROOT,"registration_scalp_refined.toml")
const LANDMARKS = ("NAS","LPA","RPA","INI")
const FRAME = "registered_realistic_stl_mm"
const VOXEL = 2.5
const ACTIVE_VIEW = Ref{Any}(nothing)
str(x) = strip(string(x))
number(x) = x isa Number ? Float64(x) : parse(Float64,str(x))

function table(path,required)
    isfile(path) || error("Required input absent: $path")
    arr,h = readdlm(path,',',Any,'\n';header=true)
    cols=Dict(lowercase(str(v))=>j for (j,v) in enumerate(vec(h)))
    # Header keys are case-normalized: access them in lowercase everywhere.
    for c in required
        haskey(cols,c) || error("File $(basename(path)) missing column $c")
    end
    arr,cols
end
function pos(row,h)
    [number(row[h[k]]) for k in ("x_mm","y_mm","z_mm")]
end
function pointdata(path; require_independence_false=true)
    req=["label","x_mm","y_mm","z_mm","coordinate_frame","independent"]
    a,h=table(path,req)
    result=Dict{String,Vector{Float64}}()
    extras=Dict{String,Dict{String,String}}()
    for i in axes(a,1)
        name=uppercase(str(a[i,h["label"]]))
        name in LANDMARKS || continue
        str(a[i,h["coordinate_frame"]])==FRAME || error("Frame mismatch in $(basename(path)) for $name")
        if require_independence_false
            lowercase(str(a[i,h["independent"]]))=="false" || error("Unexpected independence declaration in $path for $name")
        end
        result[name]=pos(view(a,i,:),h)
        extras[name]=Dict(k=>str(a[i,j]) for (k,j) in h)
    end
    all(haskey(result,k) for k in LANDMARKS) || error("Missing landmark rows in $(basename(path))")
    result,extras
end
function sensitivity(path)
    a,h=table(path,["label","x_mm","y_mm","z_mm","fallback_to_c7","coordinate_frame","independent"])
    out=Dict(k=>Vector{Vector{Float64}}() for k in LANDMARKS)
    falls=Dict(k=>0 for k in LANDMARKS)
    for i in axes(a,1)
        name=uppercase(str(a[i,h["label"]]))
        name in LANDMARKS || continue
        str(a[i,h["coordinate_frame"]])==FRAME || error("C11 frame mismatch")
        lowercase(str(a[i,h["independent"]]))=="false" || error("C11 rows cannot claim independence")
        push!(out[name],pos(view(a,i,:),h))
        falls[name]+=lowercase(str(a[i,h["fallback_to_c7"]]))=="true" ? 1 : 0
    end
    out,falls
end
function phase_a(path)
    if !isfile(path)
        return Dict{String,Vector{Float64}}()
    end
    a,h=table(path,["label","provided_x_mm","provided_y_mm","provided_z_mm"])
    d=Dict{String,Vector{Float64}}()
    for i in axes(a,1)
        name=uppercase(str(a[i,h["label"]]))
        name in LANDMARKS || continue
        try
            xyz=[number(a[i,h[k]]) for k in ("provided_x_mm","provided_y_mm","provided_z_mm")]
            all(isfinite,xyz) && (d[name]=xyz)
        catch
            # Some reference rows have deliberately unavailable coordinates.
        end
    end
    d
end
function posterior_strength(path)
    if !isfile(path)
        return (0,0,NaN)
    end
    a,h=table(path,["peak_feature_mm","above_2p5_mm"])
    n=size(a,1); positives=0; best=-Inf
    for i in axes(a,1)
        positives+=(lowercase(str(a[i,h["above_2p5_mm"]]))=="true") ? 1 : 0
        value=try number(a[i,h["peak_feature_mm"]]) catch NaN end
        isfinite(value) && (best=max(best,value))
    end
    (n,positives,isfinite(best) ? best : NaN)
end
function affine(path)
    t=TOML.parsefile(path)
    rows=t["affine_4x4_rows"]
    length(rows)==4 && all(length(r)==4 for r in rows) || error("Expected four affine rows")
    A=[Float64(rows[i][j]) for i in 1:4,j in 1:4]
    isapprox(A[4,:],[0.0,0.0,0.0,1.0];atol=1e-5) || error("Malformed affine")
    A
end
function cluster_stl(mesh,A)
    raw=GeometryBasics.coordinates(mesh)
    faces=GeometryBasics.faces(mesh)
    sums=Vector{Vector{Float64}}()
    counts=Int[]
    lookup=Dict{NTuple{3,Int32},Int32}()
    ix=Vector{Int32}(undef,length(raw))
    println("Clustering $(length(raw)) registered STL coordinate entries ($VOXEL mm voxels) ...")
    for i in eachindex(raw)
        p=raw[i]; x=Float64(p[1]); y=Float64(p[2]); z=Float64(p[3])
        q=[A[1,1]*x+A[1,2]*y+A[1,3]*z+A[1,4],
           A[2,1]*x+A[2,2]*y+A[2,3]*z+A[2,4],
           A[3,1]*x+A[3,2]*y+A[3,3]*z+A[3,4]]
        key=(Int32(floor(q[1]/VOXEL)),Int32(floor(q[2]/VOXEL)),Int32(floor(q[3]/VOXEL)))
        j=get(lookup,key,Int32(0))
        if j==0
            push!(sums,q);push!(counts,1)
            j=Int32(length(sums)); lookup[key]=j
        else
            sums[Int(j)].+=q
            counts[Int(j)]+=1
        end
        ix[i]=j
    end
    P=hcat((sums[i]./counts[i] for i in eachindex(sums))...)
    F=NTuple{3,Int32}[];seen=Set{NTuple{3,Int32}}()
    for f in faces
        length(f)==3 || continue
        a,b,c=ix[f[1]],ix[f[2]],ix[f[3]]
        (a==b||b==c||a==c) && continue
        s=sort(Int32[a,b,c]);sig=(s[1],s[2],s[3])
        sig in seen && continue
        push!(seen,sig);push!(F,(a,b,c))
    end
    @printf("Working representation: %d vertices; %d triangles\n",size(P,2),length(F))
    P,F
end
function viewer(P,F,c7,c9,old,rows)
    GLMakie.activate!(inline=false)
    verts=[Point3f(P[1,i],P[2,i],P[3,i]) for i in axes(P,2)]
    faces=[GeometryBasics.TriangleFace{Int32}(f...) for f in F]
    fig=Figure(size=(1550,900),backgroundcolor=:white)
    ax=Axis3(fig[1,1],title="C13 | automatic provisional landmarks",aspect=:data,
        azimuth=pi/2,elevation=0.15)
    mesh!(ax,GeometryBasics.Mesh(verts,faces),color=RGBf(.72,.76,.81),shading=true)
    hidedecorations!(ax);hidespines!(ax)
    for name in LANDMARKS
        scatter!(ax,[Point3f(c7[name]...)],color=:dodgerblue,markersize=22)
        scatter!(ax,[Point3f(c9[name]...)],color=:orange,markersize=24)
        lines!(ax,[Point3f(c7[name]...),Point3f(c9[name]...)],color=:orange,linewidth=3)
        if haskey(old,name)
            scatter!(ax,[Point3f(old[name]...)],color=:magenta,markersize=19)
        end
    end
    gap_ax=Axis(fig[1,2],title="C7–C9 differences and C11 parameter sensitivity",
        xlabel="Displacement (mm)",ylabel="Landmark")
    ys=collect(1:4)
    for (i,r) in enumerate(rows)
        lines!(gap_ax,[0,r.disagreement],[i,i],color=:orange,linewidth=5)
        scatter!(gap_ax,[r.disagreement],[i],color=:orange,markersize=16)
        scatter!(gap_ax,[r.max_shift],[i+0.15],color=:purple,markersize=14)
        scatter!(gap_ax,[r.median_shift],[i-0.15],color=:navy,markersize=13)
    end
    gap_ax.yticks=(ys,collect(LANDMARKS))
    ylims!(gap_ax,0.4,4.6)
    controls=fig[2,1:2]=GridLayout()
    for (j,(name,az,el)) in enumerate((("Front",pi/2,0.12),("Side",0.0,0.15),
              ("Back",-pi/2,0.12),("Top",pi/2,pi/2-0.03),
              ("Three-quarter",-pi/4,0.28)))
        b=Button(fig,label=name);controls[1,j]=b
        on(b.clicks) do _
            ax.azimuth[]=az;ax.elevation[]=el
        end
    end
    Label(fig[3,1:2],"3D: blue=C7, orange=C9, magenta=Phase A (if available) | Chart: orange=C7–C9, purple=C11 max, navy=C11 median | All provisional",fontsize=14)
    display(fig)
    ACTIVE_VIEW[]=fig
    println("GLMakie display requested.")
end
function run()
    println("\n=== PHASE C13: AUTOMATIC LANDMARK EVIDENCE AUDIT ===")
    c7path=joinpath(ROOT,"phaseC7_landmark_candidates.csv")
    c9path=joinpath(ROOT,"phaseC9_AUTOMATIC_PROVISIONAL_landmarks.csv")
    c11path=joinpath(ROOT,"phaseC11_landmark_parameter_sensitivity.csv")
    c12path=joinpath(ROOT,"phaseC12_posterior_profile_diagnostics.csv")
    for p in (c7path,c9path,c11path,c12path,HEAD,REG)
        isfile(p) || error("Missing required input: $p")
    end
    c7,_=pointdata(c7path)
    c9,extra=pointdata(c9path)
    tests,falls=sensitivity(c11path)
    old=phase_a(joinpath(ROOT,"phaseA_landmark_audit.csv"))
    nprof,nstrong,maxstrength=posterior_strength(c12path)
    rows=NamedTuple[]
    for name in LANDMARKS
        ps=tests[name];n=length(ps)
        n>0 || error("C11 scenarios absent for $name")
        shifts=[norm(p-c9[name]) for p in ps]
        disagreement=norm(c9[name]-c7[name])
        olddiff=haskey(old,name) ? norm(c9[name]-old[name]) : NaN
        c9fallback=lowercase(get(extra[name],"fallback_to_c7","false"))=="true"
        status = name=="INI" ? "UNRESOLVED_NO_DETECTED_INION" :
                 (falls[name]>0 ? "UNSTABLE_AND_UNVERIFIED" : "UNVERIFIED_GEOMETRIC_CANDIDATE")
        push!(rows,(label=name,p=c9[name],disagreement=disagreement,
              median_shift=median(shifts),max_shift=maximum(shifts),
              n=n,falls=falls[name],c9fallback=c9fallback,olddiff=olddiff,
              status=status))
        @printf("  %-3s | C7-C9 %6.2f mm | C11 median/max %5.2f/%5.2f mm | fallback %2d/%d | status %s\n",
            name,disagreement,median(shifts),maximum(shifts),falls[name],n,status)
    end
    @printf("Posterior diagnostics: %d profiles | %d above prominence criterion | strongest observed feature %.2f mm\n",
        nprof,nstrong,maxstrength)
    csv=joinpath(ROOT,"phaseC13_provisional_landmark_evidence.csv")
    open(csv,"w") do io
        println(io,"label,x_mm,y_mm,z_mm,coordinate_frame,source,independent,verified,decision_status,C7_to_C9_mm,C11_median_displacement_mm,C11_max_displacement_mm,C11_fallback_count,C11_scenario_count,C9_fallback_to_C7,C9_to_PhaseA_mm")
        for r in rows
            @printf(io,"%s,%.5f,%.5f,%.5f,%s,C9_AUTOMATIC_GEOMETRY,false,false,%s,%.3f,%.3f,%.3f,%d,%d,%s,%.3f\n",
                r.label,r.p...,FRAME,r.status,r.disagreement,r.median_shift,r.max_shift,r.falls,r.n,
                string(r.c9fallback),r.olddiff)
        end
    end
    txt=joinpath(ROOT,"phaseC13_landmark_evidence_report.txt")
    open(txt,"w") do io
        println(io,"PHASE C13 — Automatic landmark evidence audit")
        println(io,"STL: ",HEAD)
        println(io,"Coordinate frame: ",FRAME)
        println(io,"C7–C9 distances are METHOD DISAGREEMENT, not anatomy error.")
        println(io,"C11 displacements quantify PARAMETER SENSITIVITY, not accuracy.")
        println(io,"Phase A reference (where available) is transferred and unverified, not ground truth.")
        println(io,"C12 evaluated $nprof posterior profiles; $nstrong met its exploratory prominence criterion.")
        println(io,"No morphological feature was accepted as an anatomical inion.")
        for r in rows
            println(io,"$(r.label): $(r.status), C7–C9 $(round(r.disagreement,digits=2)) mm; C11 max $(round(r.max_shift,digits=2)) mm; C11 fallback $(r.falls)/$(r.n); C9 fallback $(r.c9fallback)")
        end
        println(io,"Decision: do NOT overwrite B7 montage, do NOT mark landmarks verified or independent.")
        println(io,"Next method requirement: independent fiducials or validated head-template correspondence; perform registration and report uncertainty before 10–10 reconstruction.")
        println(io,"This experiment assesses one registered head. It does not show generalization to other heads.")
    end
    println("Saved: $csv")
    println("Saved: $txt")
    println("Landmark acceptance: NONE; original 28-channel montage unchanged.")
    P,F=cluster_stl(FileIO.load(HEAD),affine(REG))
    viewer(P,F,c7,c9,old,rows)
    nothing
end
end # module
Base.invokelatest(PhaseC13LandmarkEvidenceAudit.run)
