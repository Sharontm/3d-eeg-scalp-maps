module PhaseB1SevenSites
using FileIO, MeshIO, GeometryBasics, GLMakie
using TOML, DelimitedFiles, Statistics, LinearAlgebra, Printf
const ROOT = @__DIR__
const ACTIVE_VIEW = Ref{Any}(nothing)

function numerical(v)
    v isa Number ? Float64(v) : parse(Float64,strip(string(v)))
end

function csv_data(path)
    isfile(path) || error("Missing input: $path. Run phaseA3_joint_cz_crossing.jl first.")
    data, headers = readdlm(path, ',', Any, '\n'; header=true)
    col = Dict(strip(string(name)) => i for (i,name) in enumerate(vec(headers)))
    data, col
end

function read_arcs()
    data, col = csv_data(joinpath(ROOT,"phaseA3_joint_cz_paths.csv"))
    paths = Dict{String,Matrix{Float64}}()
    for arc in ("sagittal", "transverse")
        rows = [i for i in axes(data,1) if strip(string(data[i,col["version"]]))=="joint_candidate" && strip(string(data[i,col["arc"]]))==arc]
        isempty(rows) && error("Phase A3 has no joint_candidate / $arc path")
        sort!(rows;by=i->Int(round(numerical(data[i,col["point_index"]]))))
        P = hcat(([numerical(data[i,col[k]]) for k in ("x_mm","y_mm","z_mm")] for i in rows)...)
        paths[arc] = P
    end
    paths
end

function crossing_from_candidates()
    data, col = csv_data(joinpath(ROOT,"phaseA3_joint_cz_candidates.csv"))
    selected = [i for i in axes(data,1) if lowercase(strip(string(data[i,col["selected"]])))=="true"]
    length(selected)==1 || error("Expected one selected joint Cz candidate, found $(length(selected))")
    i = only(selected)
    [numerical(data[i,col[k]]) for k in ("x_mm","y_mm","z_mm")]
end

function length_along(P)
    s=0.0
    for i in 1:(size(P,2)-1)
        s += norm(P[:,i+1]-P[:,i])
    end
    s
end

function at_fraction(P, f)
    total=length_along(P)
    remaining=f*total
    for i in 1:(size(P,2)-1)
        d=norm(P[:,i+1]-P[:,i])
        if remaining <= d || i==size(P,2)-1
            t=d<1e-12 ? 0.0 : clamp(remaining/d,0.0,1.0)
            return (1-t).*P[:,i] .+ t.*P[:,i+1]
        end
        remaining-=d
    end
    copy(P[:,end])
end

function old_sites()
    file=joinpath(ROOT,"stage19_realistic_28_channels.csv")
    if !isfile(file)
        println("No Stage 19 CSV found; skipping old-site comparison (not used for prediction).")
        return Dict{String,Vector{Float64}}()
    end
    data,col=csv_data(file)
    println("Stage 19 CSV headers: ", join(sort(collect(Base.keys(col))),", "))
    required_sets = [("x_mm","y_mm","z_mm"),("stage19_x_mm","stage19_y_mm","stage19_z_mm"),("final_x_mm","final_y_mm","final_z_mm")]
    names = findfirst(fields -> all(haskey(col, k) for k in fields), required_sets)
    if !haskey(col,"label") || isnothing(names)
        println("Stage 19 coordinate fields unavailable; no comparison layer will be shown.")
        return Dict{String,Vector{Float64}}()
    end
    coord_fields = required_sets[names]
    Dict(uppercase(strip(string(data[i,col["label"]]))) =>
         [numerical(data[i,col[k]]) for k in coord_fields] for i in axes(data,1))
end

function load_head(;voxel=2.5)
    reg=joinpath(ROOT,"registration_scalp_refined.toml")
    stl=joinpath(ROOT,"head_model","realistic_head.stl")
    isfile(stl) || error("Missing head model: $stl")
    t=TOML.parsefile(reg);r=t["affine_4x4_rows"]
    A=[Float64(r[i][j]) for i=1:4,j=1:4]
    raw=FileIO.load(stl)
    pts=GeometryBasics.coordinates(raw)
    tris=GeometryBasics.faces(raw)
    lookup=Dict{NTuple{3,Int32},Int32}()
    sx=Float64[];sy=Float64[];sz=Float64[];counts=Int32[]
    ids=Vector{Int32}(undef,length(pts))
    println("Loading and voxel-clustering $(length(pts)) registered STL coordinates ...")
    for i in eachindex(pts)
        p=pts[i]; x=Float64(p[1]);y=Float64(p[2]);z=Float64(p[3])
        X=A[1,1]*x+A[1,2]*y+A[1,3]*z+A[1,4]
        Y=A[2,1]*x+A[2,2]*y+A[2,3]*z+A[2,4]
        Z=A[3,1]*x+A[3,2]*y+A[3,3]*z+A[3,4]
        key=(Int32(floor(X/voxel)),Int32(floor(Y/voxel)),Int32(floor(Z/voxel)))
        j=get(lookup,key,Int32(0))
        if j==0
            push!(sx,X);push!(sy,Y);push!(sz,Z);push!(counts,Int32(1))
            j=Int32(length(sx));lookup[key]=j
        else
            sx[j]+=X;sy[j]+=Y;sz[j]+=Z;counts[j]+=1
        end
        ids[i]=j
    end
    P=Matrix{Float64}(undef,3,length(sx))
    for i in eachindex(sx)
        P[:,i]=[sx[i]/counts[i],sy[i]/counts[i],sz[i]/counts[i]]
    end
    F=NTuple{3,Int32}[];seen=Set{NTuple{3,Int32}}()
    for f in tris
        a,b,c=ids[f[1]],ids[f[2]],ids[f[3]]
        (a==b||b==c||a==c) && continue
        s=sort(Int32[a,b,c]);sig=(s[1],s[2],s[3])
        sig in seen && continue
        push!(seen,sig);push!(F,(a,b,c))
    end
    @printf("Working visualization: %d vertices; %d faces\n",size(P,2),length(F))
    P,F
end

function build_positions(paths, cz)
    sag=paths["sagittal"]; trans=paths["transverse"]
    # The 10-20 proportions refer to the full landmark-to-landmark arcs.
    positions=Dict{String,Vector{Float64}}(
        "FPZ"=>at_fraction(sag,.10),
        "FZ"=>at_fraction(sag,.30),
        "CZ"=>cz, # joint crossing; do NOT force 50% by snapping to another vertex
        "PZ"=>at_fraction(sag,.70),
        "OZ"=>at_fraction(sag,.90),
        "C3"=>at_fraction(trans,.30),
        "C4"=>at_fraction(trans,.70))
    # IMPORTANT: if crossing isn't at 50%, the two paths still won't be exact
    # 10-20 measurements. Report the mismatch explicitly below.
    positions
end

function viewer(P,F,paths,new,old,cz,sag_gap,trans_gap)
    GLMakie.activate!(inline=false)
    fig=Figure(size=(1450,950),backgroundcolor=:white)
    ax=Axis3(fig[1,1],aspect=:data,azimuth=pi/4,elevation=.28,
        title="Phase B1 | Seven sites from realistic-STL landmark arcs (provisional)")
    mesh=GeometryBasics.Mesh([Point3f(P[:,i]...) for i in axes(P,2)],
        [GeometryBasics.TriangleFace{Int32}(f...) for f in F])
    mesh!(ax,mesh,color=RGBf(.70,.75,.80),shading=true)
    hidedecorations!(ax);hidespines!(ax)
    pathplots=Any[]
    for (name,color) in (("sagittal",:crimson),("transverse",:royalblue))
        push!(pathplots,lines!(ax,[Point3f(paths[name][:,i]...) for i in axes(paths[name],2)],color=color,linewidth=6))
    end
    labels=["FPZ","FZ","CZ","PZ","OZ","C3","C4"]
    newpoints=[Point3f(new[k]...) for k in labels]
    scat=scatter!(ax,newpoints,color=:orange,markersize=23,strokecolor=:black,strokewidth=1)
    textplot=text!(ax,newpoints,text=labels,fontsize=19,color=:black)
    oldlabels=[k for k in labels if haskey(old,k)]
    oldpoints=[Point3f(old[k]...) for k in oldlabels]
    oldplot=isempty(oldpoints) ? nothing : scatter!(ax,oldpoints,color=(:dodgerblue,.65),markersize=16)
    lines=Any[]
    for k in oldlabels
        push!(lines,lines!(ax,[Point3f(old[k]...),Point3f(new[k]...)],color=:purple,linewidth=2))
    end
    controls=fig[2,1]=GridLayout()
    cameras=(("Front",pi/2,.12),("Side",0.,.15),("Back",-pi/2,.12),("Top",pi/2,pi/2-.03),("Three-quarter",pi/4,.30))
    for (i,(name,az,el)) in enumerate(cameras)
        b=Button(fig,label=name);controls[1,i]=b
        on(b.clicks) do _
            ax.azimuth[]=az;ax.elevation[]=el
        end
    end
    b=Button(fig,label="Toggle arcs");controls[1,6]=b
    on(b.clicks) do _
        for p in pathplots;p.visible[]=!p.visible[];end
    end
    b=Button(fig,label="Toggle old sites");controls[1,7]=b
    on(b.clicks) do _
        if oldplot!==nothing;oldplot.visible[]=!oldplot.visible[];end
        for p in lines;p.visible[]=!p.visible[];end
    end
    b=Button(fig,label="Toggle labels");controls[1,8]=b
    on(b.clicks) do _
        textplot.visible[]=!textplot.visible[]
    end
    png=joinpath(ROOT,"phaseB1_seven_sites.png")
    b=Button(fig,label="Save PNG");controls[1,9]=b
    on(b.clicks) do _
        save(png,fig);println("Saved: $png")
    end
    Label(fig[3,1],@sprintf("Orange: 7 new sites | Blue: Stage19 optional comparison | Red/blue: STL paths | Joint Cz midpoint mismatch sagittal %.2f mm / transverse %.2f mm | PROVISIONAL FIDUCIALS",sag_gap,trans_gap),fontsize=14)
    display(fig)
    ACTIVE_VIEW[]=fig
    try
        save(png,fig);println("Saved visualization PNG: $png")
    catch e
        @warn "PNG export failed; viewer is still available" exception=(e,catch_backtrace())
    end
end

function run()
    println("\n=== PHASE B1: SEVEN LANDMARK-ARC ELECTRODE CANDIDATES ===")
    paths=read_arcs()
    cz=crossing_from_candidates()
    sag=paths["sagittal"];trans=paths["transverse"]
    fs=length_along(sag); ft=length_along(trans)
    midpoint_s=at_fraction(sag,.50);midpoint_t=at_fraction(trans,.50)
    mismatch_s=norm(cz-midpoint_s);mismatch_t=norm(cz-midpoint_t)
    @printf("Arc lengths sagittal/transverse: %.2f / %.2f mm\n",fs,ft)
    @printf("Joint Cz vs 50%% arc positions: sagittal %.2f mm | transverse %.2f mm\n",mismatch_s,mismatch_t)
    new=build_positions(paths,cz)
    old=old_sites()
    output=joinpath(ROOT,"phaseB1_seven_sites.csv")
    open(output,"w") do io
        println(io,"label,x_mm,y_mm,z_mm,method,baseline_difference_mm,anatomical_status")
        for k in ("FPZ","FZ","CZ","PZ","OZ","C3","C4")
            pos=new[k];gap=haskey(old,k) ? norm(pos-old[k]) : NaN
            mode=k=="CZ" ? "joint_crossing" : "full_arc_proportional"
            @printf(io,"%s,%.5f,%.5f,%.5f,%s,%.5f,PROVISIONAL_UNVERIFIED\n",k,pos...,mode,gap)
            @printf("  %-3s (%7.2f, %7.2f, %7.2f) mm | vs Stage19: %s\n",k,pos...,
                isfinite(gap) ? @sprintf("%.2f mm",gap) : "unavailable")
        end
    end
    println("Saved: $output")
    println("CAUTION: source fiducials are NOT verified head-specific landmarks; INI is a posterior proxy.")
    println("This tests path-based layout construction, NOT actual anatomical accuracy or a complete 28-channel 10-10 derivation.")
    P,F=load_head()
    viewer(P,F,paths,new,old,cz,mismatch_s,mismatch_t)
end
run()
end
