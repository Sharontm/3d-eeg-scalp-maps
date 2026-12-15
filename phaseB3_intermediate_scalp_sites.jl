module PhaseB3IntermediateSites
using FileIO, MeshIO, GeometryBasics, GLMakie
using TOML, DelimitedFiles, Statistics, LinearAlgebra, Printf, NearestNeighbors
const ROOT = @__DIR__
const ACTIVE_VIEW = Ref{Any}(nothing)
const BASE_LABELS = ("FPZ", "FZ", "CZ", "PZ", "OZ", "C3", "C4", "F3", "F4", "P3", "P4")
number(x) = x isa Number ? Float64(x) : parse(Float64, strip(string(x)))
function read_csv(path)
    isfile(path) || error("Missing file: $path")
    vals,h = readdlm(path, ',', Any, '\n';header=true)
    cols=Dict(lowercase(strip(string(v)))=>i for (i,v) in enumerate(vec(h)))
    vals,cols
end
function read_positions(path)
    vals,h=read_csv(path)
    all(haskey(h,k) for k in ("label","x_mm","y_mm","z_mm")) ||
        error("Missing label/x_mm/y_mm/z_mm columns: $path")
    d=Dict{String,Vector{Float64}}()
    for i in axes(vals,1)
        lab=uppercase(strip(string(vals[i,h["label"]])))
        d[lab]=[number(vals[i,h[k]]) for k in ("x_mm","y_mm","z_mm")]
    end
    d
end
function registered_mesh(;voxel=2.5)
    stl=joinpath(ROOT,"head_model","realistic_head.stl")
    reg=joinpath(ROOT,"registration_scalp_refined.toml")
    A0=TOML.parsefile(reg)["affine_4x4_rows"]
    A=[Float64(A0[i][j]) for i=1:4,j=1:4]
    raw=FileIO.load(stl); verts=GeometryBasics.coordinates(raw)
    faces=GeometryBasics.faces(raw)
    sums=Vector{Vector{Float64}}();counts=Int[]
    lut=Dict{NTuple{3,Int32},Int32}()
    idx=Vector{Int32}(undef,length(verts))
    println("Voxel clustering $(length(verts)) realistic-STL coordinates ...")
    for i in eachindex(verts)
        p=verts[i];x=Float64(p[1]);y=Float64(p[2]);z=Float64(p[3])
        q=[A[1,1]*x+A[1,2]*y+A[1,3]*z+A[1,4],
           A[2,1]*x+A[2,2]*y+A[2,3]*z+A[2,4],
           A[3,1]*x+A[3,2]*y+A[3,3]*z+A[3,4]]
        k=(Int32(floor(q[1]/voxel)),Int32(floor(q[2]/voxel)),Int32(floor(q[3]/voxel)))
        j=get(lut,k,Int32(0))
        if j==0
            push!(sums,q);push!(counts,1);j=Int32(length(sums));lut[k]=j
        else
            sums[j].+=q;counts[j]+=1
        end
        idx[i]=j
    end
    P=hcat((sums[i]./counts[i] for i in eachindex(sums))...)
    F=NTuple{3,Int32}[];seen=Set{NTuple{3,Int32}}()
    for f in faces
        a,b,c=idx[f[1]],idx[f[2]],idx[f[3]]
        (a==b||b==c||a==c) && continue
        s=sort(Int32[a,b,c]);key=(s[1],s[2],s[3])
        key in seen && continue
        push!(seen,key);push!(F,(a,b,c))
    end
    @printf("Working surface: %d vertices; %d triangles\n",size(P,2),length(F))
    P,F
end
function surface_graph(P,F;zfloor=-25.,maxedge=11.)
    G=[Tuple{Int,Float64}[] for _ in axes(P,2)]
    seen=Set{Tuple{Int,Int}}()
    for (a0,b0,c0) in F
        a,b,c=Int(a0),Int(b0),Int(c0)
        for (u,v) in ((a,b),(b,c),(c,a))
            (P[3,u]>=zfloor&&P[3,v]>=zfloor) || continue
            key=minmax(u,v);key in seen && continue
            len=norm(P[:,u]-P[:,v]);len<=maxedge || continue
            push!(seen,key)
            push!(G[u],(v,len));push!(G[v],(u,len))
        end
    end
    G
end
function component(G,seed)
    yes=falses(length(G));yes[seed]=true
    queue=Int[seed];p=1
    while p<=length(queue)
        u=queue[p];p+=1
        for (v,_) in G[u]
            if !yes[v];yes[v]=true;push!(queue,v);end
        end
    end
    queue
end
function heap_push!(h,x)
    push!(h,x);i=length(h)
    while i>1
        j=i>>>1;h[j][1]<=x[1] && break
        h[i]=h[j];i=j
    end
    h[i]=x
end
function heap_pop!(h)
    x=h[1];last=pop!(h)
    if !isempty(h)
        i=1;n=length(h)
        while 2i<=n
            c=2i;c<n&&h[c+1][1]<h[c][1]&&(c+=1)
            h[c][1]>=last[1] && break
            h[i]=h[c];i=c
        end
        h[i]=last
    end
    x
end
function route(G,P,src,dst;target_y,width=18.,lambda=8.)
    dist=fill(Inf,length(G));prev=zeros(Int,length(G));dist[src]=0.
    heap=Tuple{Float64,Int}[(0.,src)]
    while !isempty(heap)
        du,u=heap_pop!(heap)
        du>dist[u]+1e-10 && continue
        u==dst && break
        for (v,len) in G[u]
            ydev=(abs(P[2,u]-target_y)+abs(P[2,v]-target_y))/2
            cost=du+len*(1+lambda*(ydev/width)^2)
            if cost<dist[v]
                dist[v]=cost;prev[v]=u;heap_push!(heap,(cost,v))
            end
        end
    end
    isfinite(dist[dst]) || error("No connected surface route between anchor and selected endpoint")
    ids=Int[];q=dst
    for _ in 1:(length(G)+1)
        push!(ids,q)
        q==src && break
        q=prev[q];q==0 && error("Broken route predecessors")
    end
    reverse!(ids)
    ids
end
function along(P,ids,t)
    seg=[norm(P[:,ids[i+1]]-P[:,ids[i]]) for i in 1:length(ids)-1]
    total=sum(seg);remaining=t*total
    for i in eachindex(seg)
        if remaining<=seg[i] || i==length(seg)
            r=seg[i]==0 ? 0. : clamp(remaining/seg[i],0.,1.)
            return (1-r).*P[:,ids[i]] .+ r.*P[:,ids[i+1]],total
        end
        remaining-=seg[i]
    end
    copy(P[:,last(ids)]),total
end
function endpoint(P,ids,anchor,side)
    # Pre-registered axes: x lateral, y anterior-posterior, z superior.
    # Endpoint selection is geometry-only: favor lateral scalp near anchor's
    # coronal y plane and moderate height below the midline anchor.
    xsign=side==:left ? -1. : 1.
    y0,z0=anchor[2],anchor[3]
    # Strictly no Stage19 or reference electrode positions enter these scores.
    candidates=[i for i in ids if xsign*P[1,i]>35 && abs(P[2,i]-y0)<16 &&
                                      P[3,i]>-20 && P[3,i]<z0-12]
    isempty(candidates) && error("No $side endpoint candidates at y=$y0; adjust mesh/registration")
    target_z=0.25*z0
    score(i)=xsign*P[1,i] - 0.65*abs(P[2,i]-y0) - 0.24*abs(P[3,i]-target_z)
    candidates[argmax(score.(candidates))]
end
function optional_old()
    file=joinpath(ROOT,"stage19_realistic_28_channels.csv")
    isfile(file) ? read_positions(file) : Dict{String,Vector{Float64}}()
end


# Each candidate is halfway along an actual scalp-mesh route between two
# independently predicted B2 anchor sites, not a straight-line midpoint.
const REQUESTED = [
    ("FC3", "F3", "C3"), ("FC4", "F4", "C4"),
    ("FCZ", "FZ", "CZ"), ("CPZ", "CZ", "PZ"),
    ("CP3", "C3", "P3"), ("CP4", "C4", "P4"),
]
function montage_names()
    path=joinpath(ROOT,"bem","electrodes_mapped.csv")
    if !isfile(path)
        @warn "Missing template montage; showing all six provisional intermediate labels. Check which belong to your 28 channels."
        return Set(first.(REQUESTED))
    end
    rows,h=read_csv(path)
    li=get(h,"label",1)
    Set(uppercase(strip(string(rows[i,li]))) for i in axes(rows,1))
end
function run()
    println("\n=== PHASE B3: INTERMEDIATE SITES ON REALISTIC STL ===")
    oldsites=read_positions(joinpath(ROOT,"phaseB2_eleven_sites.csv"))
    missing=filter(k->!haskey(oldsites,k),BASE_LABELS)
    isempty(missing) || error("B2 file missing anchors: $(join(missing,", "))")
    names=montage_names()
    wanted=[t for t in REQUESTED if t[1] in names]
    println("Requested intermediate labels found in target montage: $(join(first.(wanted),", "))")
    isempty(wanted) && error("Target montage has no selected FC/CP intermediate channels; inspect bem/electrodes_mapped.csv before adapting this step.")
    P,F=registered_mesh(); G=surface_graph(P,F)
    active=[i for i in axes(P,2) if P[3,i]>-25 && !isempty(G[i])]
    tree=KDTree(P[:,active])
    function nearest_vertex(p)
        ii,g=nn(tree,p)
        return active[ii],g
    end
    czv,czgap=nearest_vertex(oldsites["CZ"])
    comp=component(G,czv)
    allowed=Set(comp)
    @printf("Connected Cz working scalp: %d / %d vertices; Cz gap %.2f mm\n",length(comp),size(P,2),czgap)
    ctree=KDTree(P[:,comp])
    function snap(p)
        i,g=nn(ctree,p)
        return comp[i],g
    end
    predictions=Dict{String,Vector{Float64}}()
    paths=Dict{String,Vector{Int}}()
    diagnostics=NamedTuple[]
    old=optional_old()
    for (lab,a,b) in wanted
        va,ga=snap(oldsites[a]); vb,gb=snap(oldsites[b])
        max(ga,gb)<5 || error("$lab anchor too far from connected scalp graph")
        # lambda=0: shortest path by edge length, without an invented coronal plane.
        ids=route(G,P,va,vb;target_y=0.,lambda=0.)
        p,total=along(P,ids,0.5)
        midchord=(oldsites[a].+oldsites[b])./2
        _,surfacegap=nn(ctree,p)
        prior_delta=haskey(old,lab) ? norm(p-old[lab]) : NaN
        predictions[lab]=p;paths[lab]=ids
        push!(diagnostics,(label=lab,a=a,b=b,p=p,len=total,anchor_gap=max(ga,gb),
              surfacegap=surfacegap,chordgap=norm(p-midchord),prior=prior_delta))
        @printf("%-4s %-3s→%-3s | surface arc %.2f mm | endpoint gap %.2f mm | XYZ (%7.2f,%7.2f,%7.2f) mm | prior delta %s\n",
            lab,a,b,total,max(ga,gb),p...,isfinite(prior_delta) ? @sprintf("%.2f mm",prior_delta) : "n/a")
    end
    all_sites=merge(copy(oldsites),predictions)
    outfile=joinpath(ROOT,"phaseB3_intermediate_sites.csv")
    open(outfile,"w") do io
        println(io,"label,x_mm,y_mm,z_mm,source")
        for lab in sort(collect(keys(all_sites)))
            xyz=all_sites[lab]
            @printf(io,"%s,%.6f,%.6f,%.6f,%s\n",lab,xyz...,haskey(predictions,lab) ? "B3_experimental_surface_midpoint" : "B2_inherited")
        end
    end
    report=joinpath(ROOT,"phaseB3_intermediate_diagnostics.csv")
    open(report,"w") do io
        println(io,"label,start_anchor,end_anchor,path_length_mm,max_anchor_gap_mm,nearest_graph_vertex_gap_mm,straight_midpoint_difference_mm,stage19_difference_mm")
        for d in diagnostics
            @printf(io,"%s,%s,%s,%.5f,%.5f,%.5f,%.5f,%s\n",d.label,d.a,d.b,d.len,d.anchor_gap,d.surfacegap,d.chordgap,
               isfinite(d.prior) ? @sprintf("%.5f",d.prior) : "")
        end
    end
    println("Saved: $outfile")
    println("Saved: $report")
    println("WARNING: Midpoints on existing scalp routes are geometric hypotheses, NOT a clinical 10-10 construction.")
    println("WARNING: Original fiducials and inion proxy are still unverified.")
    viewer(P,F,oldsites,predictions,paths)
end
function viewer(P,F,oldsites,new,paths)
    GLMakie.activate!(inline=false)
    fig=Figure(size=(1460,940),backgroundcolor=:white)
    ax=Axis3(fig[1,1],aspect=:data,azimuth=pi/4,elevation=.28,
        title="Phase B3 | Experimental FC/CP scalp-path midpoints (anatomy UNVERIFIED)")
    geo=GeometryBasics.Mesh([Point3f(P[:,i]...) for i in axes(P,2)],
        [GeometryBasics.TriangleFace{Int32}(f...) for f in F])
    mesh!(ax,geo,color=RGBf(.70,.76,.82),shading=true)
    hidedecorations!(ax);hidespines!(ax)
    bnames=sort(collect(keys(oldsites)))
    nnames=sort(collect(keys(new)))
    basepts=[Point3f(oldsites[k]...) for k in bnames]
    newpts=[Point3f(new[k]...) for k in nnames]
    scatter!(ax,basepts,color=:dodgerblue,markersize=20)
    scatter!(ax,newpts,color=:orange,markersize=28,strokecolor=:black,strokewidth=.6)
    t=text!(ax,vcat(basepts,newpts),text=vcat(bnames,nnames),fontsize=17,color=:black)
    ps=Any[]
    for (lab,ids) in sort(collect(paths),by=first)
        cc=startswith(lab,"FC") ? :green3 : :purple
        push!(ps,lines!(ax,[Point3f(P[:,i]...) for i in ids],color=cc,linewidth=4))
    end
    ctrl=fig[2,1]=GridLayout()
    cams=(("Front",pi/2,.12),("Side",0.,.15),("Back",-pi/2,.12),
         ("Top",pi/2,pi/2-.03),("Three-quarter",pi/4,.28))
    for (i,(name,az,el)) in enumerate(cams)
        button=Button(fig,label=name);ctrl[1,i]=button
        on(button.clicks) do _
            ax.azimuth[]=az;ax.elevation[]=el
        end
    end
    btn=Button(fig,label="Toggle paths");ctrl[1,6]=btn
    on(btn.clicks) do _
        for p in ps; p.visible[]=!p.visible[]; end
    end
    btn=Button(fig,label="Toggle labels");ctrl[1,7]=btn
    on(btn.clicks) do _
        t.visible[]=!t.visible[]
    end
    png=joinpath(ROOT,"phaseB3_intermediate_sites.png")
    btn=Button(fig,label="Save PNG");ctrl[1,8]=btn
    on(btn.clicks) do _
        save(png,fig);println("Saved: $png")
    end
    Label(fig[3,1],"Blue: 11 B2 sites | Orange: new FC/CP hypotheses | Green: F→C paths | Purple: C→P paths | NOT anatomically validated",fontsize=14)
    display(fig);ACTIVE_VIEW[]=fig
    try
        save(png,fig);println("Saved screenshot: $png")
    catch e
        @warn "Could not save PNG" exception=(e,catch_backtrace())
    end
end
end # module
PhaseB3IntermediateSites.run()
