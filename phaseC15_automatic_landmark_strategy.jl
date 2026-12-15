module PhaseC15AutomaticLandmarkStrategy
using FileIO, MeshIO, GeometryBasics, GLMakie, TOML, Statistics, LinearAlgebra, Printf, DelimitedFiles, NearestNeighbors
const ROOT = @__DIR__
const HEAD = joinpath(ROOT,"head_model","realistic_head.stl")
const REG = joinpath(ROOT,"registration_scalp_refined.toml")
const VOXEL = 2.5
const ACTIVE_VIEW = Ref{Any}(nothing)
const LABELS = ("NAS","LPA","RPA","INI")
const FRAME = "registered_realistic_stl_mm"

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


str(x) = strip(string(x))
number(x) = x isa Number ? Float64(x) : parse(Float64,str(x))
function table(path)
    arr,header=readdlm(path,',',Any,'\n';header=true)
    cols=Dict(lowercase(str(v))=>j for (j,v) in enumerate(vec(header)))
    arr,cols
end
function read_c7(path)
    arr,h=table(path)
    for key in ("label","x_mm","y_mm","z_mm","coordinate_frame","source","independent")
        haskey(h,key) || error("C7 CSV missing column $key")
    end
    pts=Dict{String,Vector{Float64}}()
    spreads=Dict{String,Float64}()
    for i in axes(arr,1)
        k=uppercase(str(arr[i,h["label"]]))
        k in LABELS || continue
        str(arr[i,h["coordinate_frame"]])=="registered_realistic_stl_mm" || error("Unexpected C7 coordinate frame for $k")
        lowercase(str(arr[i,h["independent"]]))=="false" || error("C7 data must be marked non-independent")
        haskey(pts,k) && error("Repeated C7 label $k")
        pts[k]=[number(arr[i,h[c]]) for c in ("x_mm","y_mm","z_mm")]
        spreads[k]=haskey(h,"ambiguity_spread_mm") ? number(arr[i,h["ambiguity_spread_mm"]]) : NaN
    end
    all(haskey(pts,k) for k in LABELS) || error("Missing one or more C7 landmark candidates")
    pts,spreads
end
function read_reference(path)
    if !isfile(path)
        println("Phase A audit CSV absent; reference overlay will be unavailable.")
        return Dict{String,Vector{Float64}}(), Dict{String,String}()
    end
    arr,h=table(path)
    for key in ("label","source","provided_x_mm","provided_y_mm","provided_z_mm")
        haskey(h,key) || error("Phase A audit CSV missing $key")
    end
    pts=Dict{String,Vector{Float64}}()
    sources=Dict{String,String}()
    for i in axes(arr,1)
        k=uppercase(str(arr[i,h["label"]]))
        k in LABELS || continue
        xyz=try
            [number(arr[i,h[c]]) for c in ("provided_x_mm","provided_y_mm","provided_z_mm")]
        catch
            continue
        end
        all(isfinite,xyz) || continue
        pts[k]=xyz
        sources[k]=str(arr[i,h["source"]])
    end
    # The source of this file must be checked. Never silently interpret it as independent.
    println("Reference points loaded from Phase A audit; provenance must be reviewed.")
    pts,sources
end
function nearest_vertex(P,points)
    kd=KDTree(P)
    out=Dict{String,Tuple{Vector{Float64},Float64}}()
    for (k,v) in points
        idx,gap=nn(kd,v)
        out[k]=(Vector{Float64}(P[:,idx]),Float64(gap))
    end
    out
end

function read_c9(path)
    arr,h=table(path)
    for key in ("label","x_mm","y_mm","z_mm","coordinate_frame","independent","method","fallback_to_c7")
        haskey(h,key) || error("C9 CSV missing $key")
    end
    pts=Dict{String,Vector{Float64}}()
    meta=Dict{String,Tuple{String,Bool}}()
    for i in axes(arr,1)
        k=uppercase(str(arr[i,h["label"]]))
        k in LABELS || continue
        str(arr[i,h["coordinate_frame"]])==FRAME || error("C9 frame mismatch for $k")
        lowercase(str(arr[i,h["independent"]]))=="false" || error("Unexpected C9 independent flag for $k")
        pts[k]=[number(arr[i,h[c]]) for c in ("x_mm","y_mm","z_mm")]
        meta[k]=(str(arr[i,h["method"]]), lowercase(str(arr[i,h["fallback_to_c7"]]))=="true")
    end
    all(haskey(pts,k) for k in LABELS) || error("C9 CSV lacks one or more landmarks")
    pts,meta
end

function draw_view(P,F,c7,c9,refs,snaps)
    GLMakie.activate!(inline=false)
    verts=[Point3f(P[1,i],P[2,i],P[3,i]) for i in axes(P,2)]
    tris=[GeometryBasics.TriangleFace{Int32}(f...) for f in F]
    fig=Figure(size=(1460,900),backgroundcolor=:white)
    ax=Axis3(fig[1,1],title="C15 | Provisional landmark strategy (NOT anatomical validation)",aspect=:data,azimuth=pi/4,elevation=0.25)
    mesh!(ax,GeometryBasics.Mesh(verts,tris),color=RGBf(.72,.76,.81),shading=true)
    hidedecorations!(ax);hidespines!(ax)
    c7pts=[Point3f(c7[k]...) for k in LABELS]
    c9pts=[Point3f(c9[k]...) for k in LABELS]
    refkeys=[k for k in LABELS if haskey(refs,k)]
    refpts=[Point3f(refs[k]...) for k in refkeys]
    snpts=[Point3f(snaps[k][1]...) for k in refkeys]
    showc7=Observable(true)
    showref=Observable(true)
    showlabels=Observable(true)
    scatter!(ax,c7pts,color=:dodgerblue,markersize=16,visible=showc7)
    scatter!(ax,c9pts,color=:orange,markersize=21)
    scatter!(ax,refpts,color=:magenta,marker=:diamond,markersize=23,visible=showref)
    scatter!(ax,snpts,color=:cyan,marker=:rect,markersize=16,visible=showref)
    linesegs=Point3f[]
    for k in refkeys
        push!(linesegs,Point3f(refs[k]...)); push!(linesegs,Point3f(snaps[k][1]...))
    end
    linesegments!(ax,linesegs,color=:magenta,linewidth=3,visible=showref)
    c9labels=text!(ax,c9pts,text=[k*" C9?" for k in LABELS],color=:black,fontsize=15,visible=showlabels)
    c7labels=text!(ax,c7pts,text=[k*" C7?" for k in LABELS],color=:blue,fontsize=12,visible=lift((a,b)->a&&b,showlabels,showc7))
    reflabels=text!(ax,refpts,text=[k*" Phase A?" for k in refkeys],color=:darkmagenta,fontsize=12,visible=lift((a,b)->a&&b,showlabels,showref))
    controls=fig[2,1]=GridLayout()
    presets=(("Front",pi/2,0.12),("Side",0.0,0.15),("Back",-pi/2,0.12),("Top",pi/2,pi/2-0.03),("Three-quarter",pi/4,0.30))
    for (j,(name,az,el)) in enumerate(presets)
        btn=Button(fig,label=name);controls[1,j]=btn
        on(btn.clicks) do _
            ax.azimuth[]=az;ax.elevation[]=el
        end
    end
    b1=Button(fig,label="Toggle Phase A");controls[1,6]=b1
    on(b1.clicks) do _
        showref[]=!showref[]
    end
    b2=Button(fig,label="Toggle C7");controls[1,7]=b2
    on(b2.clicks) do _
        showc7[]=!showc7[]
    end
    b3=Button(fig,label="Toggle labels");controls[1,8]=b3
    on(b3.clicks) do _
        showlabels[]=!showlabels[]
    end
    Label(fig[3,1],"Blue=C7 | Orange=chosen provisional C9/C7 | Magenta=Phase A | Cyan=snapped Phase A | All unverified",fontsize=14)
    display(fig)
    ACTIVE_VIEW[]=fig
    println("GLMakie display requested.")
end


function c11_stats(path,baseline)
    arr,h=table(path)
    for key in ("label","x_mm","y_mm","z_mm","fallback_to_c7","coordinate_frame","independent")
        haskey(h,key) || error("C11 CSV missing column $key")
    end
    lengths=Dict(k=>Float64[] for k in LABELS)
    fallbacks=Dict(k=>0 for k in LABELS)
    for i in axes(arr,1)
        k=uppercase(str(arr[i,h["label"]]))
        k in LABELS || continue
        str(arr[i,h["coordinate_frame"]])==FRAME || error("C11 frame mismatch for $k")
        lowercase(str(arr[i,h["independent"]]))=="false" || error("C11 cannot be declared independent")
        p=[number(arr[i,h[q]]) for q in ("x_mm","y_mm","z_mm")]
        push!(lengths[k],norm(p-baseline[k]))
        fallbacks[k]+=lowercase(str(arr[i,h["fallback_to_c7"]]))=="true" ? 1 : 0
    end
    for k in LABELS
        length(lengths[k])==27 || error("Expected 27 C11 scenarios for $k, got $(length(lengths[k]))")
    end
    Dict(k=>(median(lengths[k]),maximum(lengths[k]),fallbacks[k],length(lengths[k])) for k in LABELS)
end

function posterior_stats(path)
    if !isfile(path)
        return (-1,-1,NaN)
    end
    arr,h=table(path)
    for key in ("peak_feature_mm","above_2p5_mm")
        haskey(h,key) || error("C12 CSV missing $key")
    end
    n=size(arr,1)
    successes=0
    strongest=0.0
    for i in axes(arr,1)
        successes+=lowercase(str(arr[i,h["above_2p5_mm"]]))=="true" ? 1 : 0
        v=try number(arr[i,h["peak_feature_mm"]]) catch NaN end
        isfinite(v) && (strongest=max(strongest,v))
    end
    (n,successes,strongest)
end

function run()
    println("\n=== PHASE C15: AUTOMATIC PROVISIONAL LANDMARK STRATEGY ===")
    needed=(HEAD, REG, joinpath(ROOT,"phaseC7_landmark_candidates.csv"),
            joinpath(ROOT,"phaseC9_AUTOMATIC_PROVISIONAL_landmarks.csv"),
            joinpath(ROOT,"phaseC11_landmark_parameter_sensitivity.csv"))
    for p in needed
        isfile(p) || error("Missing required input $(basename(p))")
    end
    c7,spread=read_c7(joinpath(ROOT,"phaseC7_landmark_candidates.csv"))
    c9,meta=read_c9(joinpath(ROOT,"phaseC9_AUTOMATIC_PROVISIONAL_landmarks.csv"))
    refs,refsource=read_reference(joinpath(ROOT,"phaseA_landmark_audit.csv"))
    s=c11_stats(joinpath(ROOT,"phaseC11_landmark_parameter_sensitivity.csv"),c9)
    posterior=posterior_stats(joinpath(ROOT,"phaseC12_posterior_profile_diagnostics.csv"))
    n,success,best=posterior
    @printf("Posterior contour evidence: %d scenarios, %d successful features, strongest %.2f mm\n",n,success,best)

    # Fixed, explicit policy: never use Phase A as automatic truth. Use C9 only
    # when detector did not fall back, otherwise C7, and retain blocking flags.
    chosen=Dict{String,Vector{Float64}}()
    source=Dict{String,String}()
    flags=Dict{String,String}()
    for k in LABELS
        method,fallback=meta[k]
        med,mx,falls,count=s[k]
        diff=norm(c9[k]-c7[k])
        if fallback
            chosen[k]=copy(c7[k]);source[k]="C7_GEOMETRIC_FALLBACK"
        else
            chosen[k]=copy(c9[k]);source[k]="C9_AUTOMATIC_GEOMETRY"
        end
        reasons=String["ANATOMY_NOT_VERIFIED"]
        if k=="INI"
            push!(reasons,"NO_RELIABLE_OCCIPITAL_FEATURE")
        end
        falls>0 && push!(reasons,"DETECTOR_FALLBACK_IN_PARAMETER_GRID")
        mx>10 && push!(reasons,"PARAMETER_VARIATION_GT10MM")
        med>5 && push!(reasons,"MEDIAN_VARIATION_GT5MM")
        diff>20 && push!(reasons,"C7_C9_DISAGREEMENT_GT20MM")
        if haskey(refs,k) && norm(refs[k]-chosen[k])>20
            push!(reasons,"PHASEA_DISAGREEMENT_GT20MM")
        end
        flags[k]=join(reasons,";")
        @printf("  %-3s | source %-23s | C7-C9 %6.2f mm | C11 median/max %5.2f/%5.2f mm | fallback %2d/%d | %s\n",
                 k,source[k],diff,med,mx,falls,count,flags[k])
    end
    out=joinpath(ROOT,"phaseC15_PROVISIONAL_landmark_strategy.csv")
    open(out,"w") do io
        println(io,"label,x_mm,y_mm,z_mm,coordinate_frame,selected_source,anatomical_status,independent,used_as_ground_truth,c7_to_c9_mm,c11_median_shift_mm,c11_max_shift_mm,c11_fallback_count,c11_scenarios,c7_ambiguity_spread_mm,phaseA_available,phaseA_to_selected_mm,phaseA_source,quality_flags")
        for k in LABELS
            p=chosen[k]; med,mx,falls,count=s[k]
            phase= haskey(refs,k) ? @sprintf("%.5f",norm(refs[k]-p)) : ""
            pa_source=replace(get(refsource,k,""),","=>";")
            @printf(io,"%s,%.5f,%.5f,%.5f,%s,%s,PROVISIONAL_UNVERIFIED,false,false,%.5f,%.5f,%.5f,%d,%d,%.5f,%s,%s,%s,%s\n",
                k,p...,FRAME,source[k],norm(c9[k]-c7[k]),med,mx,falls,count,
                get(spread,k,NaN),string(haskey(refs,k)),phase,pa_source,flags[k])
        end
    end
    report=joinpath(ROOT,"phaseC15_landmark_strategy_report.txt")
    open(report,"w") do io
        println(io,"PHASE C15 — AUTOMATIC LANDMARK STRATEGY / INTERNAL PROVISIONAL OUTPUT")
        println(io,"All four points are UNVERIFIED. No independent reference measurements are available.")
        println(io,"Policy: choose C9 only if it is not a fallback; otherwise retain C7.")
        println(io,"No point is accepted on anatomical grounds. Phase A is comparison only.")
        println(io,"Head-specific frame: $FRAME. Existing STL registration does not generalize to another head.")
        println(io,"C11 sensitivity is NOT anatomical localization error.")
        println(io,"C12 posterior profiles: $n tested, $success passing, strongest $best mm")
        println(io,"C16 must retain unverified flags and must not silently report 10-10 accuracy.")
        for k in LABELS
            println(io,"$k: $(source[k]); $(flags[k])")
        end
    end
    println("Saved: ",out)
    println("Saved: ",report)
    println("Selected positions are an explicit EXPERIMENTAL input for C16, not validated fiducials.")
    P,F=cluster_stl(FileIO.load(HEAD),affine(REG))
    snaps=nearest_vertex(P,refs)
    draw_view(P,F,c7,chosen,refs,snaps)
    nothing
end
end
Base.invokelatest(PhaseC15AutomaticLandmarkStrategy.run)
