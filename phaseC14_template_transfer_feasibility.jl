module PhaseC14TemplateTransferFeasibility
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

function diagnose(c7,c9,meta,refs,src,P)
    snaps=nearest_vertex(P,refs)
    c9snap=nearest_vertex(P,c9)
    output=joinpath(ROOT,"phaseC14_template_transfer_feasibility.csv")
    lines=String[]
    open(output,"w") do io
        println(io,"label,c7_x_mm,c7_y_mm,c7_z_mm,c9_x_mm,c9_y_mm,c9_z_mm,c9_method,c9_fallback,phaseA_available,phaseA_source,phaseA_x_mm,phaseA_y_mm,phaseA_z_mm,phaseA_surface_gap_mm,phaseA_to_c9_mm,phaseA_snap_to_c9_mm,c9_surface_gap_mm,screen_status,independent_truth,coordinate_frame")
        for k in LABELS
            a=c7[k]; b=c9[k]; method,fallback=meta[k]
            cg=c9snap[k][2]
            if haskey(refs,k)
                r=refs[k]
                rg=snaps[k][2]
                delta=norm(r-b)
                snapdelta=norm(snaps[k][1]-b)
                # The 5-mm value is only an exploratory mesh-proximity screening limit.
                state=rg<=5 ? "ON_MESH_TRANSFER_UNVERIFIED" : "OFF_MESH_TRANSFER_UNVERIFIED"
                @printf(io,"%s,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%s,%s,true,%s,%.5f,%.5f,%.5f,%.4f,%.4f,%.4f,%.4f,%s,false,%s\n",
                    k,a...,b...,method,string(fallback),replace(get(src,k,"unknown"),","=>";"),r...,rg,delta,snapdelta,cg,state,FRAME)
                line=@sprintf("%-3s | phaseA→surface %6.2f mm | phaseA→C9 %6.2f mm | projected phaseA→C9 %6.2f mm | C9→surface %5.2f mm | %s",k,rg,delta,snapdelta,cg,state)
                println("  ",line);push!(lines,line)
            else
                @printf(io,"%s,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%s,%s,false,,,,,,,,%.4f,NO_TEMPLATE_REFERENCE,false,%s\n",
                    k,a...,b...,method,string(fallback),cg,FRAME)
                line=@sprintf("%-3s | No Phase A template reference; C9→surface %5.2f mm | %s",k,cg,"NO_TEMPLATE_REFERENCE")
                println("  ",line);push!(lines,line)
            end
        end
    end
    rpt=joinpath(ROOT,"phaseC14_template_transfer_feasibility_report.txt")
    open(rpt,"w") do io
        println(io,"Phase C14 — diagnostic of existing transferred reference points")
        println(io,"Coordinate frame: ",FRAME)
        println(io,"Phase A reference provenance must be verified; these are not independent landmarks.")
        println(io,"Reference gap and pairwise disagreement are not anatomical localization errors.")
        println(io,"The 5-mm gap is an exploratory mesh-surface proximity screen, not an EEG tolerance.")
        println(io,"The nearest vertex is on a 2.5-mm voxel-clustered representation; gaps are approximate.")
        println(io,"A close-to-mesh reference cannot prove that the correct landmark was transferred.")
        println(io,"INI transfer unavailable from Phase A. No anatomical inion is determined.")
        println(io,"Original 28 electrode positions remain untouched.")
        foreach(x->println(io,x),lines)
    end
    println("Saved: ",output)
    println("Saved: ",rpt)
    snaps,c9snap
end

function draw_view(P,F,c7,c9,refs,snaps)
    GLMakie.activate!(inline=false)
    verts=[Point3f(P[1,i],P[2,i],P[3,i]) for i in axes(P,2)]
    tris=[GeometryBasics.TriangleFace{Int32}(f...) for f in F]
    fig=Figure(size=(1460,900),backgroundcolor=:white)
    ax=Axis3(fig[1,1],title="C14 | Existing transfer versus automatic candidates (UNVERIFIED)",aspect=:data,azimuth=pi/4,elevation=0.25)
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
    Label(fig[3,1],"Blue=C7 | Orange=C9 | Magenta=Phase A transferred | Cyan=nearest STL vertex | No method is independent ground truth",fontsize=14)
    display(fig)
    ACTIVE_VIEW[]=fig
    println("GLMakie display requested.")
end

function run()
    println("\n=== PHASE C14: EXISTING TEMPLATE TRANSFER FEASIBILITY ===")
    for p in (HEAD,REG,joinpath(ROOT,"phaseC7_landmark_candidates.csv"),joinpath(ROOT,"phaseC9_AUTOMATIC_PROVISIONAL_landmarks.csv"))
        isfile(p) || error("Missing input: $p")
    end
    c7,_=read_c7(joinpath(ROOT,"phaseC7_landmark_candidates.csv"))
    c9,meta=read_c9(joinpath(ROOT,"phaseC9_AUTOMATIC_PROVISIONAL_landmarks.csv"))
    refs,src=read_reference(joinpath(ROOT,"phaseA_landmark_audit.csv"))
    P,F=cluster_stl(FileIO.load(HEAD),affine(REG))
    snaps,_=diagnose(c7,c9,meta,refs,src,P)
    draw_view(P,F,c7,c9,refs,snaps)
    nothing
end
end
Base.invokelatest(PhaseC14TemplateTransferFeasibility.run)
