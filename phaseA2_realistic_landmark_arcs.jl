module PhaseA2RealisticArcs
using FileIO, MeshIO, GeometryBasics, GLMakie
using NearestNeighbors, TOML, Statistics, LinearAlgebra, Printf, DelimitedFiles
const ROOT = @__DIR__
const ACTIVE_VIEW = Ref{Any}(nothing)
function affine(path)
    t=TOML.parsefile(path)
    r=t["affine_4x4_rows"]
    length(r)==4 && all(length(x)==4 for x in r) || error("Expected 4 affine_4x4_rows")
    A=[Float64(r[i][j]) for i=1:4,j=1:4]
    isapprox(A[4,:],[0.,0.,0.,1.];atol=1e-5) || error("Invalid 4x4 registration")
    A
end
function apply_affine(v,A)
    x,y,z=Float64(v[1]),Float64(v[2]),Float64(v[3])
    [A[1,1]*x+A[1,2]*y+A[1,3]*z+A[1,4],
     A[2,1]*x+A[2,2]*y+A[2,3]*z+A[2,4],
     A[3,1]*x+A[3,2]*y+A[3,3]*z+A[3,4]]
end

# Use GeometryBasics offset face indices directly. Voxel clustering reduces
# millions of STL coordinate entries but preserves nondegenerate face links.
function cluster_stl(mesh,A; voxel=2.5)
    raw=GeometryBasics.coordinates(mesh)
    faces=GeometryBasics.faces(mesh)
    lookup=Dict{NTuple{3,Int32},Int32}()
    sums=Vector{Vector{Float64}}(); counts=Int[]
    ix=Vector{Int32}(undef,length(raw))
    println("Clustering $(length(raw)) STL coordinate entries into $voxel mm voxels ...")
    for i in eachindex(raw)
        q=apply_affine(raw[i],A)
        key=(Int32(floor(q[1]/voxel)),Int32(floor(q[2]/voxel)),Int32(floor(q[3]/voxel)))
        j=get(lookup,key,Int32(0))
        if j==0
            push!(sums,q);push!(counts,1)
            j=Int32(length(sums));lookup[key]=j
        else
            sums[j].+=q;counts[j]+=1
        end
        ix[i]=j
    end
    P=hcat((sums[i]./counts[i] for i in eachindex(sums))...)
    F=NTuple{3,Int32}[];seen=Set{NTuple{3,Int32}}()
    for f in faces
        length(f)==3 || continue
        a,b,c=ix[f[1]],ix[f[2]],ix[f[3]]
        (a==b||b==c||a==c) && continue
        k=sort(Int32[a,b,c]);sig=(k[1],k[2],k[3])
        sig in seen && continue
        push!(seen,sig);push!(F,(a,b,c))
    end
    @printf("Simplified connected face representation: %d vertices; %d triangles\n",size(P,2),length(F))
    P,F
end

# Retained scalp component used in earlier stages: z floor and edge length.
# Important: this is a working-surface MASK, not an anatomically segmented scalp.
function working_component(P,F; floor=-25.,maxedge=11.)
    n=size(P,2);G=[Int[] for _ in 1:n]
    for (a0,b0,c0) in F
        a,b,c=Int(a0),Int(b0),Int(c0)
        for (u,v) in ((a,b),(b,c),(c,a))
            (P[3,u]>=floor && P[3,v]>=floor) || continue
            norm(P[:,u]-P[:,v])<=maxedge || continue
            push!(G[u],v);push!(G[v],u)
        end
    end
    eligible=[i for i in 1:n if P[3,i]>=floor && !isempty(G[i])]
    isempty(eligible) && error("Empty upper working surface; check registration coordinate system")
    seed=eligible[argmax(P[3,eligible])]
    seen=falses(n);seen[seed]=true
    queue=Int[seed];p=1
    while p<=length(queue)
        i=queue[p];p+=1
        for j in G[i]
            if !seen[j]
                seen[j]=true;push!(queue,j)
            end
        end
    end
    component=[i for i in eligible if seen[i]]
    @printf("Crown-connected working component: %d / %d simplified vertices\n",length(component),n)
    length(component)>1000 || error("Working component too small")
    component
end

be_i32(io)=Int(reinterpret(Int32,ntoh(read(io,UInt32))))
be_f32(io)=Float64(reinterpret(Float32,ntoh(read(io,UInt32))))
function reference_fif(path)
    d=Dict{String,Vector{Float64}}()
    open(path) do io
        while Base.position(io)+16 <= filesize(path)
            kind=be_i32(io); typ=be_i32(io); sz=be_i32(io); nxt=be_i32(io)
            0<=sz<=10000000 || error("Invalid FIF tag size")
            data=IOBuffer(read(io,sz))
            if kind==213 && typ==33 && sz==20
                kindpt=be_i32(data); ident=be_i32(data)
                xyz=[be_f32(data),be_f32(data),be_f32(data)].*1000
                if kindpt==1 && ident in (1,2,3)
                    d[Dict(1=>"LPA",2=>"NAS",3=>"RPA")[ident]]=xyz
                end
            end
            nxt==-1 && break
            nxt>0 && seek(io,nxt)
        end
    end
    all(haskey(d,k) for k in ("NAS","LPA","RPA")) || error("FIF lacks NAS/LPA/RPA")
    d
end
function target_csv(path)
    data,header=readdlm(path,',',Any,'\n';header=true)
    h=Dict(lowercase(strip(string(v)))=>i for (i,v) in enumerate(vec(header)))
    for field in ("label","x_mm","y_mm","z_mm")
        haskey(h,field) || error("Target landmarks CSV missing column $field")
    end
    d=Dict{String,Vector{Float64}}()
    for row in axes(data,1)
        lab=uppercase(strip(string(data[row,h["label"]])))
        lab in ("NAS","LPA","RPA","INI") || error("Unknown landmark label $lab")
        haskey(d,lab) && error("Duplicate landmark $lab")
        d[lab]=[data[row,h[c]] isa Number ? Float64(data[row,h[c]]) : parse(Float64,string(data[row,h[c]])) for c in ("x_mm","y_mm","z_mm")]
    end
    all(haskey(d,k) for k in ("NAS","LPA","RPA")) || error("Target landmark CSV must contain NAS, LPA and RPA")
    d
end

function posterior_proxy(P, fid)
    # Heuristic candidate, deliberately NOT identified as an anatomical inion.
    # Posterior direction is -Y under the current MRI-like registered axes.
    xmid=(fid["LPA"][1]+fid["RPA"][1])/2
    znas=fid["NAS"][3]
    inds=[i for i in axes(P,2) if abs(P[1,i]-xmid)<12 &&
          abs(P[3,i]-znas)<22 && P[2,i]<fid["NAS"][2]-50]
    isempty(inds) && return nothing
    idx=inds[argmin(P[2,inds])]
    P[:,idx]
end

function audit(P,F,fid; reference_only=true)
    alltree=KDTree(P)
    scalp_ids=working_component(P,F)
    scalp_tree=KDTree(P[:,scalp_ids])
    rows=NamedTuple[]
    for label in ("NAS","LPA","RPA","INI")
        haskey(fid,label) || continue
        pos=fid[label]
        i,d_all=nn(alltree,pos)
        j,d_scalp=nn(scalp_tree,pos)
        q_all=P[:,i];q_scalp=P[:,scalp_ids[j]]
        push!(rows,(label=label,p=pos,all=q_all,scalp=q_scalp,
                    d_all=d_all,d_scalp=d_scalp,
                    source=reference_only ? "FSAVERAGE_REFERENCE_ONLY" : "TARGET_MEASURED_UNVERIFIED_COORD_FRAME"))
    end
    rows
end


# Explicit graph on connected STL triangles. No dependency on Graphs.jl.
function surface_graph(P,F; min_z=-95.0,maxedge=11.0)
    n=size(P,2)
    G=[Vector{Tuple{Int,Float64}}() for _ in 1:n]
    seen=Set{Tuple{Int,Int}}()
    count=0
    for (a0,b0,c0) in F
        a,b,c=Int(a0),Int(b0),Int(c0)
        for (u,v) in ((a,b),(b,c),(c,a))
            (P[3,u] >= min_z && P[3,v] >= min_z) || continue
            key=minmax(u,v)
            key in seen && continue
            w=norm(P[:,u]-P[:,v])
            w<=maxedge || continue
            push!(seen,key)
            push!(G[u],(v,w)); push!(G[v],(u,w))
            count+=1
        end
    end
    println("Full-head measurement graph: $count unique edges; z floor $min_z mm")
    G
end

# Connected component containing crown. This avoids silently routing between
# separated mesh pieces and exposes when ear/face vertices are unreachable.
function component_from(G,seed)
    visited=falses(length(G));visited[seed]=true
    queue=Int[seed]; pos=1
    while pos<=length(queue)
        u=queue[pos];pos+=1
        for (v,_) in G[u]
            if !visited[v]
                visited[v]=true;push!(queue,v)
            end
        end
    end
    queue
end

# Small, allocation-friendly binary min-heap for Dijkstra.
function heap_push!(h::Vector{Tuple{Float64,Int}}, x::Tuple{Float64,Int})
    push!(h,x);i=length(h)
    while i>1
        p=i>>>1
        h[p][1]<=x[1] && break
        h[i]=h[p];i=p
    end
    h[i]=x
end
function heap_pop!(h::Vector{Tuple{Float64,Int}})
    isempty(h) && error("Empty Dijkstra queue")
    first=h[1]; last=pop!(h)
    if !isempty(h)
        i=1;n=length(h)
        while 2i<=n
            c=2i
            c<n && h[c+1][1]<h[c][1] && (c+=1)
            h[c][1]>=last[1] && break
            h[i]=h[c];i=c
        end
        h[i]=last
    end
    first
end

function shortest_path(G,P,src,dst; axis::Int, plane::Float64,
                       width::Float64=30.0,lambda::Float64=7.0)
    n=length(G)
    dist=fill(Inf,n);prev=zeros(Int,n)
    dist[src]=0.0;heap=Tuple{Float64,Int}[(0.0,src)]
    while !isempty(heap)
        du,u=heap_pop!(heap)
        du>dist[u]+1e-10 && continue
        u==dst && break
        for (v,len) in G[u]
            delta=0.5*(abs(P[axis,u]-plane)+abs(P[axis,v]-plane))
            weight=len*(1 + lambda*(delta/width)^2)
            cand=du+weight
            if cand<dist[v]
                dist[v]=cand;prev[v]=u
                heap_push!(heap,(cand,v))
            end
        end
    end
    isfinite(dist[dst]) || return Int[], Inf
    path=Int[];q=dst
    while q!=0
        push!(path,q)
        q==src && break
        q=prev[q]
    end
    reverse!(path)
    path,dist[dst]
end

function physical_length(P,ids)
    sum(norm(P[:,ids[i+1]]-P[:,ids[i]]) for i in 1:length(ids)-1;init=0.0)
end

function point_on_path(P,ids,fraction)
    total=physical_length(P,ids)
    wanted=clamp(fraction,0.,1.)*total
    traversed=0.0
    for i in 1:length(ids)-1
        a,b=ids[i],ids[i+1]
        step=norm(P[:,b]-P[:,a])
        if traversed+step>=wanted
            t=step>0 ? (wanted-traversed)/step : 0.
            return (1-t).*P[:,a].+t.*P[:,b]
        end
        traversed+=step
    end
    P[:,last(ids)]
end

function show_phaseA2(P,F,landmarks,snapped,paths,midline_points)
    GLMakie.activate!(inline=false)
    verts=[Point3f(P[1,i],P[2,i],P[3,i]) for i in axes(P,2)]
    faces=[GeometryBasics.TriangleFace{Int32}(f...) for f in F]
    fig=Figure(size=(1500,930),backgroundcolor=:white)
    ax=Axis3(fig[1,1],title="Phase A2 | landmark-based routes on REALISTIC STL (provisional)",
        aspect=:data,azimuth=pi/4,elevation=0.28)
    mesh!(ax,GeometryBasics.Mesh(verts,faces),color=RGBf(.72,.76,.81),shading=true)
    hidedecorations!(ax);hidespines!(ax)
    for (name,ids,col) in (("Sagittal",get(paths,"sagittal",Int[]),:crimson),
                            ("Transverse",get(paths,"transverse",Int[]),:royalblue))
        if length(ids)>1
            coords=[Point3f(P[:,i]...) for i in ids]
            lines!(ax,coords,color=col,linewidth=6)
        end
    end
    names=sort(collect(keys(landmarks)))
    coords=[Point3f(landmarks[name]...) for name in names]
    targetmarkers=scatter!(ax,coords,color=:magenta,markersize=22)
    txt=text!(ax,coords,text=names,color=:black,fontsize=17)
    matched=[Point3f(snapped[name].p...) for name in names]
    scatter!(ax,matched,color=:limegreen,markersize=13)
    seg=Point3f[]
    for name in names
        push!(seg,Point3f(landmarks[name]...));push!(seg,Point3f(snapped[name].p...))
    end
    gapplot=linesegments!(ax,seg,color=:darkorange,linewidth=2)
    if !isempty(midline_points)
        fracnames=["10%","30%","50%","70%","90%"]
        pts=[Point3f(midline_points[k]...) for k in 1:length(midline_points)]
        scatter!(ax,pts,color=:yellow,strokecolor=:black,strokewidth=1,markersize=15)
        text!(ax,pts,text=fracnames,color=:black,fontsize=13)
    end
    controls=fig[2,1]=GridLayout()
    presets=(("Front",pi/2,0.12),("Side",0.,0.15),("Back",-pi/2,0.12),
            ("Top",pi/2,pi/2-0.03),("Three-quarter",pi/4,0.30))
    for (i,(name,az,el)) in enumerate(presets)
        b=Button(fig,label=name);controls[1,i]=b
        on(b.clicks) do _
            ax.azimuth[]=az;ax.elevation[]=el
        end
    end
    b=Button(fig,label="Toggle labels");controls[1,6]=b
    on(b.clicks) do _
        txt.visible[]=!txt.visible[]
    end
    b=Button(fig,label="Toggle gap lines");controls[1,7]=b
    on(b.clicks) do _
        gapplot.visible[]=!gapplot.visible[]
    end
    b=Button(fig,label="Save PNG");controls[1,8]=b
    on(b.clicks) do _
        fn=joinpath(ROOT,"phaseA2_realistic_landmark_arcs.png")
        save(fn,fig);println("Saved: $fn")
    end
    Label(fig[3,1],"Red = NAS–crown–INI candidate | Blue = LPA–crown–RPA | Magenta = input landmarks | Green = connected-mesh anchors | Yellow = experimental midline fractions",fontsize=13)
    display(fig)
    ACTIVE_VIEW[]=fig
    png=joinpath(ROOT,"phaseA2_realistic_landmark_arcs.png")
    try
        save(png,fig);println("Saved visualization PNG: $png")
    catch e
        @warn "PNG export failed; viewer may still work" exception=(e,catch_backtrace())
    end
    fig
end

function run()
    println("\n=== PHASE A2: PROVISIONAL LANDMARK SCALP ARCS ON REALISTIC STL ===")
    stl=joinpath(ROOT,"head_model","realistic_head.stl")
    reg=joinpath(ROOT,"registration_scalp_refined.toml")
    fidfile=joinpath(ROOT,"target_landmarks.csv")
    reference_only=!isfile(fidfile)
    fid=reference_only ? reference_fif(joinpath(ROOT,"bem","fsaverage-fiducials.fif")) : target_csv(fidfile)
    if reference_only
        println("Landmarks: fsaverage NAS/LPA/RPA reference ONLY — unverified on this head")
    else
        println("Landmarks: target_landmarks.csv; verify same coordinate frame as registered STL")
    end
    P,F=cluster_stl(FileIO.load(stl),affine(reg);voxel=2.5)
    working=working_component(P,F)
    crown=working[argmax(P[3,working])]
    crownpt=P[:,crown]
    ini=haskey(fid,"INI") ? fid["INI"] : posterior_proxy(P,fid)
    ini===nothing && error("Cannot estimate posterior proxy. Supply target_landmarks.csv with INI.")
    landmarks=Dict{String,Vector{Float64}}(key=>copy(val) for (key,val) in fid)
    landmarks["INI"]=ini
    landmarks["CROWN_PROXY"]=crownpt
    println("INI source: ",haskey(fid,"INI") ? "supplied target INI" : "geometric proxy — NOT anatomical inion")
    # Full-head connectivity is necessary to connect ear fiducials. The graph
    # includes non-scalp facial/ear areas, so routes are provisional hypotheses.
    G=surface_graph(P,F;min_z=-95,maxedge=11)
    comp=component_from(G,crown)
    @printf("Connected head component containing crown: %d / %d vertices\n",length(comp),size(P,2))
    tree=KDTree(P[:,comp]);snap=Dict{String,NamedTuple}()
    for name in ("NAS","INI","LPA","RPA","CROWN_PROXY")
        j,d=nn(tree,landmarks[name]);id=comp[j]
        snap[name]=(id=id,p=P[:,id],gap=d)
        @printf("  %-12s  nearest connected-head gap %.2f mm\n",name,d)
    end
    if any(snap[k].gap>12 for k in ("NAS","INI","LPA","RPA"))
        println("WARNING: at least one fiducial is >12 mm from connected head surface.")
    end
    xplane=(landmarks["LPA"][1]+landmarks["RPA"][1])/2
    yplane=crownpt[2]
    specs=(("sagittal","NAS","CROWN_PROXY","INI",1,xplane,25.0,12.0),
           ("transverse","LPA","CROWN_PROXY","RPA",2,yplane,40.0,5.0))
    paths=Dict{String,Vector{Int}}()
    sums=NamedTuple[]
    for (name,a,via,b,axis,plane,width,lambda) in specs
        p1,c1=shortest_path(G,P,snap[a].id,snap[via].id;axis=axis,plane=plane,width=width,lambda=lambda)
        p2,c2=shortest_path(G,P,snap[via].id,snap[b].id;axis=axis,plane=plane,width=width,lambda=lambda)
        if isempty(p1)||isempty(p2)
            @warn "No connected graph route" arc=name
            continue
        end
        path=vcat(p1,p2[2:end]);paths[name]=path
        left=physical_length(P,p1);right=physical_length(P,p2)
        lateral=maximum(abs.(P[axis,path].-plane))
        total=left+right
        @printf("%-12s  length %.1f mm | halves %.1f / %.1f mm | via %.1f%% | max plane deviation %.1f mm\n",
                 name,total,left,right,100*left/total,lateral)
        push!(sums,(arc=name,arc_mm=total,first_half_mm=left,second_half_mm=right,
                    midpoint_fraction=left/total,max_plane_deviation_mm=lateral,
                    vertex_count=length(path)))
    end
    midpoints=Vector{Float64}[]
    if haskey(paths,"sagittal")
        midpoints=[point_on_path(P,paths["sagittal"],f) for f in (0.1,0.3,0.5,0.7,0.9)]
    end
    out=joinpath(ROOT,"phaseA2_arc_points.csv")
    open(out,"w") do io
        println(io,"arc,point_index,vertex_id,x_mm,y_mm,z_mm")
        for (name,ids) in sort(collect(paths);by=first)
            for (j,id) in enumerate(ids)
                @printf(io,"%s,%d,%d,%.5f,%.5f,%.5f\n",name,j,id,P[:,id]...)
            end
        end
    end
    println("Saved: $out")
    out=joinpath(ROOT,"phaseA2_arc_summary.csv")
    open(out,"w") do io
        println(io,"arc,length_mm,first_half_mm,second_half_mm,waypoint_fraction,max_plane_deviation_mm,vertex_count")
        for r in sums
            @printf(io,"%s,%.5f,%.5f,%.5f,%.5f,%.5f,%d\n",r.arc,r.arc_mm,r.first_half_mm,
                    r.second_half_mm,r.midpoint_fraction,r.max_plane_deviation_mm,r.vertex_count)
        end
    end
    println("Saved: $out")
    println("CAUTION: fiducials are ",reference_only ? "transferred fsaverage references" : "supplied target metadata", "; inion may be a proxy.")
    println("CAUTION: shortest paths are penalized STL mesh-edge routes, NOT independently measured 10-20 scalp arcs.")
    println("No electrode positions were overwritten.")
    show_phaseA2(P,F,landmarks,snap,paths,midpoints)
end

run()
end
