module PhaseB2FrontoParietal
using FileIO, MeshIO, GeometryBasics, GLMakie
using TOML, DelimitedFiles, Statistics, LinearAlgebra, Printf, NearestNeighbors
const ROOT = @__DIR__
const ACTIVE_VIEW = Ref{Any}(nothing)
const BASE_LABELS = ("FPZ", "FZ", "CZ", "PZ", "OZ", "C3", "C4")
const EXTRA_LABELS = ("F3", "F4", "P3", "P4")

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
function show_view(P,F,b1,new,routes,old,rows)
    GLMakie.activate!(inline=false)
    fig=Figure(size=(1460,940),backgroundcolor=:white)
    ax=Axis3(fig[1,1],aspect=:data,azimuth=pi/4,elevation=.30,
        title="Phase B2 | Frontal/parietal candidates on REALISTIC STL (experimental)")
    mm=GeometryBasics.Mesh([Point3f(P[:,i]...) for i in axes(P,2)],
        [GeometryBasics.TriangleFace{Int32}(f...) for f in F])
    mesh!(ax,mm,color=RGBf(.70,.75,.80),shading=true)
    hidedecorations!(ax);hidespines!(ax)
    basepts=[Point3f(b1[k]...) for k in BASE_LABELS]
    scatter!(ax,basepts,color=:dodgerblue,markersize=19)
    newlabs=collect(EXTRA_LABELS)
    newpts=[Point3f(new[k]...) for k in newlabs]
    scatter!(ax,newpts,color=:orange,markersize=25,strokecolor=:black,strokewidth=1)
    labelplot=text!(ax,vcat(basepts,newpts),text=vcat(collect(BASE_LABELS),newlabs),fontsize=18,color=:black)
    routeplots=Any[]
    for (name,ids) in sort(collect(routes),by=first)
        color=startswith(name,"F") ? :green3 : :purple
        push!(routeplots,lines!(ax,[Point3f(P[:,i]...) for i in ids],color=color,linewidth=5))
    end
    compar=Any[]
    for k in newlabs
        haskey(old,k) || continue
        push!(compar,scatter!(ax,[Point3f(old[k]...)],color=(:royalblue,.45),markersize=14))
        push!(compar,lines!(ax,[Point3f(old[k]...),Point3f(new[k]...)],color=:gray40,linewidth=2))
    end
    controls=fig[2,1]=GridLayout()
    cameras=(("Front",pi/2,.12),("Side",0.,.15),("Back",-pi/2,.12),
             ("Top",pi/2,pi/2-.03),("Three-quarter",pi/4,.3))
    for (i,(name,az,el)) in enumerate(cameras)
        b=Button(fig,label=name);controls[1,i]=b
        on(b.clicks) do _
            ax.azimuth[]=az;ax.elevation[]=el
        end
    end
    b=Button(fig,label="Toggle paths");controls[1,6]=b
    on(b.clicks) do _
        for p in routeplots;p.visible[]=!p.visible[];end
    end
    b=Button(fig,label="Toggle old sites");controls[1,7]=b
    on(b.clicks) do _
        for p in compar;p.visible[]=!p.visible[];end
    end
    b=Button(fig,label="Toggle labels");controls[1,8]=b
    on(b.clicks) do _
        labelplot.visible[]=!labelplot.visible[]
    end
    png=joinpath(ROOT,"phaseB2_frontal_parietal_sites.png")
    b=Button(fig,label="Save PNG");controls[1,9]=b
    on(b.clicks) do _
        save(png,fig);println("Saved: $png")
    end
    Label(fig[3,1],"Blue: 7 Phase B1 sites | Orange: 4 NEW geometric candidates | Green: frontal arcs | Purple: parietal arcs | Landmarks UNVERIFIED",fontsize=14)
    display(fig);ACTIVE_VIEW[]=fig
    try
        save(png,fig);println("Saved visualization PNG: $png")
    catch e
        @warn "PNG export failed" exception=(e,catch_backtrace())
    end
end
function run()
    println("\n=== PHASE B2: FRONTAL/PARIETAL REALISTIC-STL ARCS ===")
    b1=read_positions(joinpath(ROOT,"phaseB1_seven_sites.csv"))
    all(haskey(b1,k) for k in BASE_LABELS) || error("B1 must contain all seven named sites")
    old=optional_old()
    P,F=registered_mesh();G=surface_graph(P,F)
    active=[i for i in axes(P,2) if P[3,i]>-25 && !isempty(G[i])]
    tree=KDTree(P[:,active])
    # Anchor vertices are only selected from the STL graph; no electrode lookup used.
    routes=Dict{String,Vector{Int}}()
    predictions=Dict{String,Vector{Float64}}()
    records=NamedTuple[]
    for (region,mid,neg,pos) in (("frontal","FZ","F3","F4"),
                                  ("parietal","PZ","P3","P4"))
        anchor=b1[mid]
        ai,dgap=nn(tree,anchor);source=active[ai]
        comp=component(G,source)
        @printf("%-8s anchor %s -> mesh gap %.2f mm | connected vertices %d\n",region,mid,dgap,length(comp))
        dgap<8 || error("$mid anchor too far from STL component: $(round(dgap,digits=2)) mm")
        for (side,label) in ((:left,neg),(:right,pos))
            target=endpoint(P,comp,anchor,side)
            ids=route(G,P,source,target;target_y=anchor[2])
            # Our 60%-from-midline lateral rule is an EXPLORATORY geometric
            # hypothesis, NOT a standardized 10-20 or 10-10 measurement rule.
            q,len=along(P,ids,.60)
            predictions[label]=q
            routes[label]=ids
            delta=haskey(old,label) ? norm(q-old[label]) : NaN
            dev=maximum(abs(P[2,i]-anchor[2]) for i in ids)
            push!(records,(label=label,region=region,side=string(side),x=q[1],y=q[2],z=q[3],
                route_mm=len,anchor_gap=dgap,max_y_dev=dev,old_gap=delta,endpoint_x=P[1,target],endpoint_z=P[3,target]))
            @printf("  %-3s XYZ (%.2f, %.2f, %.2f) mm | STL path %.1f mm | max coronal drift %.1f mm | Stage19 delta %s\n",
                label,q...,len,dev,isfinite(delta) ? @sprintf("%.2f mm",delta) : "unavailable")
        end
    end
    out=joinpath(ROOT,"phaseB2_eleven_sites.csv")
    open(out,"w") do io
        println(io,"label,x_mm,y_mm,z_mm,method,anatomical_status")
        for k in BASE_LABELS
            p=b1[k];@printf(io,"%s,%.5f,%.5f,%.5f,phaseB1_provisional,UNVERIFIED\n",k,p...)
        end
        for k in EXTRA_LABELS
            p=predictions[k];@printf(io,"%s,%.5f,%.5f,%.5f,experimental_fronto_parietal_arc,UNVERIFIED\n",k,p...)
        end
    end
    diag=joinpath(ROOT,"phaseB2_arc_diagnostics.csv")
    open(diag,"w") do io
        println(io,"label,region,side,x_mm,y_mm,z_mm,arc_length_mm,anchor_snap_gap_mm,max_coronal_drift_mm,stage19_difference_mm,endpoint_x_mm,endpoint_z_mm")
        for r in records
            @printf(io,"%s,%s,%s,%.5f,%.5f,%.5f,%.4f,%.4f,%.4f,%.4f,%.5f,%.5f\n",
                r.label,r.region,r.side,r.x,r.y,r.z,r.route_mm,r.anchor_gap,r.max_y_dev,r.old_gap,r.endpoint_x,r.endpoint_z)
        end
    end
    println("Saved: $out");println("Saved: $diag")
    println("CAUTION: F3/F4/P3/P4 are geometry-derived HYPOTHESES, not validated 10-10 coordinates.")
    println("Reference NAS/LPA/RPA and posterior inion still unverified; B1 sites inherit their uncertainty.")
    show_view(P,F,b1,predictions,routes,old,records)
end
run()
end
