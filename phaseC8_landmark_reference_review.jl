module PhaseC8LandmarkReview
using FileIO, MeshIO, GeometryBasics, GLMakie, TOML, Statistics, LinearAlgebra, Printf, DelimitedFiles, NearestNeighbors
const ROOT = @__DIR__
const HEAD = joinpath(ROOT,"head_model","realistic_head.stl")
const REG = joinpath(ROOT,"registration_scalp_refined.toml")
const VOXEL = 2.5
const ACTIVE_VIEW = Ref{Any}(nothing)
const LABELS = ("NAS","LPA","RPA","INI")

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
function report(c7,spreads,ref,src,snaps)
    path=joinpath(ROOT,"phaseC8_landmark_reference_review.csv")
    open(path,"w") do io
        println(io,"label,c7_x_mm,c7_y_mm,c7_z_mm,c7_ambiguity_spread_mm,reference_available,reference_source,reference_x_mm,reference_y_mm,reference_z_mm,c7_to_reference_mm,reference_full_stl_vertex_gap_mm,review_status")
        for k in LABELS
            p=c7[k]
            if haskey(ref,k)
                q=ref[k]; d=norm(p-q); gap=snaps[k][2]
                @printf(io,"%s,%.5f,%.5f,%.5f,%.3f,true,%s,%.5f,%.5f,%.5f,%.4f,%.4f,UNVERIFIED\n",k,p...,spreads[k],replace(get(src,k,"unknown"),","=>";"),q...,d,gap)
                @printf("  %-3s C7 vs PhaseA supplied coordinate: %6.2f mm | reference-to-full-STL vertex gap %6.2f mm | C7 spread %5.2f mm\n",k,d,gap,spreads[k])
            else
                @printf(io,"%s,%.5f,%.5f,%.5f,%.3f,false,,,,,,,UNVERIFIED\n",k,p...,spreads[k])
                @printf("  %-3s no Phase A reference | C7 spread %.2f mm\n",k,spreads[k])
            end
        end
    end
    println("Saved: $path")
    println("Distances between two unverified methods are DISAGREEMENT, not anatomy error.")
    println("Reference points are displayed as supplied, not automatically projected onto the mesh.")
end
function draw_view(P,F,c7,ref,snaps)
    GLMakie.activate!(inline=false)
    verts=[Point3f(P[1,i],P[2,i],P[3,i]) for i in axes(P,2)]
    tris=[GeometryBasics.TriangleFace{Int32}(f...) for f in F]
    fig=Figure(size=(1460,900),backgroundcolor=:white)
    ax=Axis3(fig[1,1],title="Phase C8 | STL geometry versus Phase A reference (neither verified)",aspect=:data,azimuth=pi/4,elevation=0.25)
    mesh!(ax,GeometryBasics.Mesh(verts,tris),color=RGBf(.72,.76,.81),shading=true)
    hidedecorations!(ax);hidespines!(ax)
    cp=[Point3f(c7[k]...) for k in LABELS]
    scatter!(ax,cp,color=:limegreen,markersize=23)
    ctext=text!(ax,cp,text=[k*" C7?" for k in LABELS],color=:black,fontsize=16)
    keys_with_ref=[k for k in LABELS if haskey(ref,k)]
    rp=[Point3f(ref[k]...) for k in keys_with_ref]
    # Visibility through observable; reuse artists instead of re-creating scenes.
    ref_obs=Observable(true)
    refplot=scatter!(ax,rp,color=:magenta,markersize=20,marker=:diamond,visible=ref_obs)
    rtext=text!(ax,rp,text=[k*" Phase A?" for k in keys_with_ref],fontsize=14,color=:darkmagenta,visible=ref_obs)
    segments=Point3f[]
    for k in keys_with_ref
        push!(segments,Point3f(c7[k]...));push!(segments,Point3f(ref[k]...))
    end
    linesegments!(ax,segments,color=:orangered,linewidth=3,visible=ref_obs)
    snapped=Observable(false)
    snappts=[Point3f(snaps[k][1]...) for k in keys_with_ref]
    scatter!(ax,snappts,color=:cyan,markersize=18,marker=:rect,visible=snapped)
    showlabels=Observable(true)
    on(showlabels) do v
        ctext.visible[]=v
        rtext.visible[]=v && ref_obs[]
    end
    on(ref_obs) do v
        rtext.visible[]=v && showlabels[]
    end
    controls=fig[2,1]=GridLayout()
    presets=(("Front",pi/2,0.12),("Side",0.0,0.15),("Back",-pi/2,0.12),
             ("Top",pi/2,pi/2-0.03),("Three-quarter",pi/4,0.30))
    for (j,(name,az,el)) in enumerate(presets)
        btn=Button(fig,label=name);controls[1,j]=btn
        on(btn.clicks) do _
            ax.azimuth[]=az;ax.elevation[]=el
        end
    end
    b1=Button(fig,label="Toggle Phase A");controls[1,6]=b1
    on(b1.clicks) do _
        ref_obs[]=!ref_obs[]
    end
    b2=Button(fig,label="Toggle labels");controls[1,7]=b2
    on(b2.clicks) do _
        showlabels[]=!showlabels[]
    end
    b3=Button(fig,label="Toggle snapped reference");controls[1,8]=b3
    on(b3.clicks) do _
        snapped[]=!snapped[]
    end
    Label(fig[3,1],"Green = C7 geometric candidates | Magenta = Phase A supplied reference | Cyan = nearest full-STL vertex | Orange = disagreement",fontsize=14)
    display(fig)
    ACTIVE_VIEW[]=fig
    println("GLMakie display requested; switch to Makie on macOS.")
    fig
end
function run()
    println("\n=== PHASE C8: LANDMARK REFERENCE DISAGREEMENT REVIEW ===")
    c7path=joinpath(ROOT,"phaseC7_landmark_candidates.csv")
    for p in (HEAD,REG,c7path)
        isfile(p) || error("Missing input: $p")
    end
    c7,spreads=read_c7(c7path)
    ref,src=read_reference(joinpath(ROOT,"phaseA_landmark_audit.csv"))
    # Phase A audit contains either fsaverage transfer or user-supplied values;
    # inspect its source column before drawing conclusions.
    P,F=cluster_stl(FileIO.load(HEAD),affine(REG))
    snaps=nearest_vertex(P,ref)
    report(c7,spreads,ref,src,snaps)
    draw_view(P,F,c7,ref,snaps)
    nothing
end
end
Base.invokelatest(PhaseC8LandmarkReview.run)
