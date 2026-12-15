module Stage20RealisticValidation
using FileIO, MeshIO, GeometryBasics, GLMakie
using LinearAlgebra, Statistics, DelimitedFiles, NearestNeighbors, TOML, Printf
const ROOT = @__DIR__

function affine()
    r = TOML.parsefile(joinpath(ROOT, "registration_scalp_refined.toml"))["affine_4x4_rows"]
    length(r)==4 && all(length(x)==4 for x in r) || error("Invalid 4x4 affine rows")
    [Float64(r[i][j]) for i in 1:4, j in 1:4]
end

function transformed(p,A)
    x,y,z = Float64(p[1]),Float64(p[2]),Float64(p[3])
    return (A[1,1]*x+A[1,2]*y+A[1,3]*z+A[1,4],
            A[2,1]*x+A[2,2]*y+A[2,3]*z+A[2,4],
            A[3,1]*x+A[3,2]*y+A[3,3]*z+A[3,4])
end

function electrodes()
    file = joinpath(ROOT,"stage16_realistic_head_candidates.csv")
    isfile(file) || error("Missing Stage 16 CSV: $file")
    rows, header = readdlm(file, ',', Any, '\n'; header=true)
    col = Dict(strip(string(name))=>i for (i,name) in enumerate(vec(header)))
    old = Dict{String,Vector{Float64}}()
    new = Dict{String,Vector{Float64}}()
    changed = Set{String}()
    for i in axes(rows,1)
        k = uppercase(strip(string(rows[i,col["label"]])))
        old[k] = [Float64(rows[i,col[s]]) for s in ("original_x_mm", "original_y_mm", "original_z_mm")]
        new[k] = [Float64(rows[i,col[s]]) for s in ("stage16_x_mm", "stage16_y_mm", "stage16_z_mm")]
        if norm(old[k]-new[k]) > 1e-4
            push!(changed,k)
        end
    end
    return old,new,changed
end

# Vertex clustering: every original triangle is inspected. Nearby original
# vertices are grouped into ~voxel_mm bins; triangles collapsing to a line or
# point are dropped. Unlike triangle STRIDING, this preserves surface coverage.
function cluster_mesh(raw, A; voxel_mm=2.5)
    pts=GeometryBasics.coordinates(raw)
    faces=GeometryBasics.faces(raw)
    n=length(pts)
    lookup=Dict{NTuple{3,Int32},Int32}()
    sx=Float64[];sy=Float64[];sz=Float64[]; counts=Int32[]
    point_ids=Vector{Int32}(undef,n)
    println("Clustering $n STL coordinate entries with voxel size $(voxel_mm) mm ...")
    for i in eachindex(pts)
        x,y,z=transformed(pts[i],A)
        cell=(Int32(floor(x/voxel_mm)),Int32(floor(y/voxel_mm)),Int32(floor(z/voxel_mm)))
        id=get(lookup,cell,Int32(0))
        if id==0
            push!(sx,x);push!(sy,y);push!(sz,z);push!(counts,Int32(1))
            id=Int32(length(sx)); lookup[cell]=id
        else
            sx[id]+=x;sy[id]+=y;sz[id]+=z;counts[id]+=1
        end
        point_ids[i]=id
    end
    P=Matrix{Float64}(undef,3,length(sx))
    for i in eachindex(sx)
        P[1,i]=sx[i]/counts[i];P[2,i]=sy[i]/counts[i];P[3,i]=sz[i]/counts[i]
    end
    outfaces=NTuple{3,Int32}[]
    seen=Set{NTuple{3,Int32}}()
    for f in faces
        length(f)==3 || continue
        # GeometryBasics OffsetInteger is valid for indexing arrays directly.
        a,b,c=(point_ids[f[1]],point_ids[f[2]],point_ids[f[3]])
        (a==b || b==c || a==c) && continue
        s=sort([a,b,c])
        signature=(s[1],s[2],s[3])
        signature in seen && continue
        push!(seen,signature)
        push!(outfaces,(a,b,c))
    end
    println("Simplified connected surface representation: $(size(P,2)) vertices; $(length(outfaces)) triangles")
    return P,outfaces
end

function graph(P, faces; z_floor=-25.0, max_edge=11.0)
    n=size(P,2)
    edges=[Vector{Tuple{Int,Float64}}() for _ in 1:n]
    edge_seen=Set{Tuple{Int32,Int32}}()
    for f in faces
        a,b,c=Int(f[1]),Int(f[2]),Int(f[3])
        for (u,v) in ((a,b),(b,c),(c,a))
            min(P[3,u],P[3,v]) >= z_floor || continue
            key=(Int32(min(u,v)),Int32(max(u,v)))
            key in edge_seen && continue
            push!(edge_seen,key)
            w=norm(P[:,u]-P[:,v])
            (w>1e-8 && w<=max_edge) || continue
            push!(edges[u],(v,w));push!(edges[v],(u,w))
        end
    end
    println("Scalp graph: $(sum(length,edges)÷2) edges, z floor $(z_floor) mm")
    edges
end

# In-module binary min-heap; no new dependencies.
function heappush!(heap::Vector{Tuple{Float64,Int}}, pair)
    push!(heap,pair);i=length(heap)
    while i>1
        j=i÷2
        heap[j][1]<=heap[i][1] && break
        heap[i],heap[j]=heap[j],heap[i];i=j
    end
end
function heappop!(heap::Vector{Tuple{Float64,Int}})
    out=heap[1];last=pop!(heap)
    isempty(heap) && return out
    heap[1]=last;i=1
    while 2i<=length(heap)
        j=2i
        if j<length(heap) && heap[j+1][1]<heap[j][1]
            j+=1
        end
        heap[i][1]<=heap[j][1] && break
        heap[i],heap[j]=heap[j],heap[i];i=j
    end
    out
end
function shortest_path(edges,start,goal)
    n=length(edges);d=fill(Inf,n);prev=zeros(Int,n)
    d[start]=0.0;heap=Tuple{Float64,Int}[(0.0,start)]
    while !isempty(heap)
        cost,u=heappop!(heap)
        cost>d[u]+1e-9 && continue
        u==goal && break
        for (v,w) in edges[u]
            nd=cost+w
            if nd<d[v]
                d[v]=nd;prev[v]=u;heappush!(heap,(nd,v))
            end
        end
    end
    isfinite(d[goal]) || return Int[],Inf
    path=Int[];u=goal
    while u!=0
        push!(path,u);u=prev[u]
    end
    reverse!(path)
    path,d[goal]
end

function route_data(P,edges,sites)
    zfloor=-25.0
    ids=findall(P[3,:].>=zfloor)
    tree=KDTree(P[:,ids])
    positions=Dict{String,Int}()
    snap=Dict{String,Float64}()
    for (name,p) in sites
        nearest,dist=knn(tree,p,1,true)
        positions[name]=ids[nearest[1]]
        snap[name]=dist[1]
    end
    paths=Dict{String,Vector{Int}}()
    summaries=NamedTuple[]
    for (region,a,b,c) in ROUTES
        haskey(positions,a) && haskey(positions,b) && haskey(positions,c) || continue
        p1,d1=shortest_path(edges,positions[a],positions[b])
        p2,d2=shortest_path(edges,positions[b],positions[c])
        if isempty(p1)||isempty(p2)
            @warn "No connected scalp path for $region. Increase voxel resolution or edge threshold."
            continue
        end
        paths[region]=vcat(p1,p2[2:end])
        push!(summaries,(region=region,arc=d1+d2,left=d1,right=d2,
                         snap=maximum((snap[a],snap[b],snap[c])),
                         midpoint=abs(d1-d2)/2))
    end
    paths,summaries
end

function write_metrics(path, records)
    open(path,"w") do io
        println(io,"set,region,scalp_path_mm,left_half_mm,right_half_mm,max_anchor_snap_mm,half_arc_imbalance_mm")
        for (set,stats) in records
            for r in stats
                @printf(io,"%s,%s,%.5f,%.5f,%.5f,%.5f,%.5f\n",set,r.region,r.arc,r.left,r.right,r.snap,r.midpoint)
            end
        end
    end
end



# Read the MRI-space fsaverage landmarks. These are REGISTRATION metadata,
# not automatically detected landmarks of the realistic STL.
be_i32(io)=Int(reinterpret(Int32,ntoh(read(io,UInt32))))
be_f32(io)=Float64(reinterpret(Float32,ntoh(read(io,UInt32))))
function read_fiducials(path)
    fid=Dict{String,Vector{Float64}}()
    open(path) do io
        while position(io)+16 <= filesize(path)
            kind=be_i32(io); typ=be_i32(io); sz=be_i32(io); nxt=be_i32(io)
            0 <= sz <= 10000000 || error("Bad FIF tag size")
            data=IOBuffer(read(io,sz))
            if kind==213 && typ==33 && sz==20
                kindpt=be_i32(data); ident=be_i32(data)
                xyz=[be_f32(data),be_f32(data),be_f32(data)].*1000
                if kindpt==1 && ident in (1,2,3)
                    fid[Dict(1=>"LPA",2=>"NAS",3=>"RPA")[ident]]=xyz
                end
            end
            nxt==-1 && break
            nxt>0 && seek(io,nxt)
        end
    end
    all(haskey(fid,k) for k in ("NAS","LPA","RPA")) || error("FIF lacks fiducials")
    fid
end

# Linear interpolation ON an STL-derived edge route; no reference C3/C4
# coordinates are read here.
function point_at(P,route,fraction)
    length(route)>1 || error("Cannot interpolate path with fewer than 2 vertices")
    lengths=[norm(P[:,route[i+1]]-P[:,route[i]]) for i in 1:length(route)-1]
    target=clamp(fraction,0.0,1.0)*sum(lengths)
    acc=0.0
    for i in eachindex(lengths)
        if target <= acc+lengths[i] || i==length(lengths)
            alpha=clamp((target-acc)/max(lengths[i],eps()),0.0,1.0)
            return collect((1-alpha).*P[:,route[i]] .+ alpha.*P[:,route[i+1]])
        end
        acc+=lengths[i]
    end
    error("No interpolation result")
end

# Restrict snapping to graph vertices above the z floor, excluding isolated
# vertices. The projected fiducials can be quite far from scalp because LPA
# and RPA are ear landmarks and the working graph excludes lower surfaces.
function vertex_near(P,G,point;floor=-25.0)
    ids=[i for i in axes(P,2) if P[3,i]>=floor && !isempty(G[i])]
    isempty(ids) && error("Scalp graph has no eligible vertices")
    j,dist=nn(KDTree(P[:,ids]),point)
    ids[j],dist
end

# If a snapped ear landmark is on a disconnected mesh island, choose another
# nearby vertex in the SAME component as CZ. This avoids inventing a path.
function component_mask(G,seed)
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
    visited
end
function nearest_in_component(P,mask,p;floor=-25.0)
    ids=[i for i in eachindex(mask) if mask[i] && P[3,i]>=floor]
    isempty(ids)&&error("No vertices in scalp component")
    j,gap=nn(KDTree(P[:,ids]),p)
    ids[j],gap
end



function load_integrated()
    path=joinpath(ROOT,"stage19_realistic_28_channels.csv")
    isfile(path) || error("Missing Stage 19 CSV. Run stage19_realistic_28_channel_integration.jl first: $path")
    rows,hdr=readdlm(path,',',Any,'\n';header=true)
    columns=Dict(strip(string(v))=>i for (i,v) in enumerate(vec(hdr)))
    required=("label","x_mm","y_mm","z_mm","source","stage16_x_mm","stage16_y_mm","stage16_z_mm")
    all(haskey(columns,k) for k in required) || error("Stage 19 CSV missing columns")
    current=Dict{String,Vector{Float64}}()
    prior=Dict{String,Vector{Float64}}()
    provenance=Dict{String,String}()
    for i in axes(rows,1)
        label=uppercase(strip(string(rows[i,columns["label"]])))
        haskey(current,label) && error("Duplicate channel: $label")
        current[label]=[Float64(rows[i,columns[k]]) for k in ("x_mm","y_mm","z_mm")]
        prior[label]=[Float64(rows[i,columns[k]]) for k in ("stage16_x_mm","stage16_y_mm","stage16_z_mm")]
        provenance[label]=strip(string(rows[i,columns["source"]]))
    end
    length(current)==28 || @warn "Expected 28 channels, found $(length(current))"
    current,prior,provenance
end

# Edge graph remains a working graph, NOT an exact continuous scalp surface.
# For a more meaningful distance check, inspect neighboring STL-derived
# triangle interiors, not only the nearest vertex.
function nearest_triangle_local(P,F,vertex_faces,tree,ids,p; k=12)
    neighbors,_=knn(tree,p,min(k,length(ids)),true)
    candidates=Set{Int}()
    for j in neighbors, f in vertex_faces[ids[j]]
        push!(candidates,f)
    end
    if isempty(candidates)
        return Inf
    end
    best=Inf
    for fi in candidates
        a,b,c=F[fi]
        best=min(best,point_triangle_distance(p,P[:,a],P[:,b],P[:,c]))
    end
    best
end

# Standard closest point to triangle, by region tests (Ericson algorithm).
function point_triangle_distance(p,a,b,c)
    ab=b-a; ac=c-a; ap=p-a
    d1=dot(ab,ap); d2=dot(ac,ap)
    if d1<=0 && d2<=0
        return norm(ap)
    end
    bp=p-b;d3=dot(ab,bp);d4=dot(ac,bp)
    if d3>=0 && d4<=d3
        return norm(bp)
    end
    vc=d1*d4-d3*d2
    if vc<=0 && d1>=0 && d3<=0
        v=d1/(d1-d3);return norm(p-(a+v*ab))
    end
    cp=p-c;d5=dot(ab,cp);d6=dot(ac,cp)
    if d6>=0 && d5<=d6
        return norm(cp)
    end
    vb=d5*d2-d1*d6
    if vb<=0 && d2>=0 && d6<=0
        w=d2/(d2-d6);return norm(p-(a+w*ac))
    end
    va=d3*d6-d5*d4
    if va<=0 && (d4-d3)>=0 && (d5-d6)>=0
        w=(d4-d3)/((d4-d3)+(d5-d6));return norm(p-(b+w*(c-b)))
    end
    denom=va+vb+vc
    if abs(denom)<=1e-12
        return minimum((norm(p-a),norm(p-b),norm(p-c)))
    end
    v=vb/denom;w=vc/denom
    norm(p-(a+v*ab+w*ac))
end

function side_expectation(name)
    # Odd numeric EEG suffixes conventionally denote left hemisphere,
    # even suffixes right; midline labels ending z are excluded.
    m=match(r"(\d+)$",name)
    isnothing(m) && return 0
    isodd(parse(Int,m.captures[1])) ? -1 : 1
end

function run_checks(P,F,G,current,prior,provenance)
    labels=sort(collect(keys(current)))
    czid,czsnap=vertex_near(P,G,current["CZ"])
    component=component_mask(G,czid)
    ncomp=count(component)
    all_working=[i for i in axes(P,2) if P[3,i]>=-25 && !isempty(G[i])]
    connected=[i for i in all_working if component[i]]
    println("CZ-connected working component: $ncomp / $(size(P,2)) vertices; working candidates: $(length(all_working))")
    treeall=KDTree(P[:,all_working])
    treecomponent=KDTree(P[:,connected])
    vfaces=[Int[] for _ in axes(P,2)]
    for (i,(a,b,c)) in enumerate(F)
        push!(vfaces[a],i);push!(vfaces[b],i);push!(vfaces[c],i)
    end
    # Pair distances are Euclidean distances, NOT on-surface electrode spacing.
    pairs=Tuple{String,String,Float64}[]
    nearest=Dict{String,Tuple{String,Float64}}()
    for i in eachindex(labels)
        ki=labels[i];best=Inf;bestname=""
        for j in eachindex(labels)
            i==j && continue
            kj=labels[j];d=norm(current[ki]-current[kj])
            if d<best best=d;bestname=kj end
            if j>i push!(pairs,(ki,kj,d)) end
        end
        nearest[ki]=(bestname,best)
    end
    output=NamedTuple[]
    for name in labels
        p=current[name]
        ia,da=nn(treeall,p)
        ic,dc=nn(treecomponent,p)
        localtri=nearest_triangle_local(P,F,vfaces,treeall,all_working,p)
        closest_connected=connected[ic]
        sign=side_expectation(name)
        sidepass=sign==0 || (sign<0 && p[1]<0) || (sign>0 && p[1]>0)
        # Being close to *some* STL vertex doesn't mean scalp connectivity.
        comp_near = component[all_working[ia]]
        displacement=norm(p-prior[name])
        nearname,neardist=nearest[name]
        # Conservative visualization flags, not clinical thresholds.
        flags=String[]
        !sidepass && push!(flags,"LEFT_RIGHT")
        localtri>4 && push!(flags,"SURFACE_GT4MM")
        dc>6 && push!(flags,"CZ_COMPONENT_GT6MM")
        !comp_near && push!(flags,"NEAREST_VERTEX_OFF_CZ_COMPONENT")
        neardist<8 && push!(flags,"PAIR_LT8MM")
        displacement>15 && push!(flags,"SHIFT_GT15MM")
        push!(output,(label=name,source=provenance[name],position=p,prior=prior[name],
                      nearest_vertex_mm=da,local_triangle_mm=localtri,
                      cz_component_mm=dc,cz_component_vertex=closest_connected,
                      near_vertex_in_component=comp_near,side_ok=sidepass,
                      prior_shift_mm=displacement,nearest_channel=nearname,
                      nearest_channel_distance_mm=neardist,flags=flags))
    end
    output,ncomp,pairs,czsnap
end

function write_qa(rows,ncomp,pairs,czsnap)
    csv=joinpath(ROOT,"stage20_electrode_QA.csv")
    open(csv,"w") do io
        println(io,"label,source,x_mm,y_mm,z_mm,stage16_shift_mm,nearest_vertex_mm,local_triangle_estimate_mm,CZ_component_vertex_gap_mm,nearest_vertex_in_CZ_component,side_ok,nearest_channel,nearest_channel_mm,flags")
        for r in rows
            @printf(io,"%s,%s,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%s,%s,%s,%.5f,%s\n",
                    r.label,r.source,r.position...,r.prior_shift_mm,
                    r.nearest_vertex_mm,r.local_triangle_mm,r.cz_component_mm,
                    string(r.near_vertex_in_component),string(r.side_ok),
                    r.nearest_channel,r.nearest_channel_distance_mm,
                    isempty(r.flags) ? "OK" : join(r.flags,";"))
        end
    end
    bad=[r for r in rows if !isempty(r.flags)]
    localgaps=[r.local_triangle_mm for r in rows]
    shifts=[r.prior_shift_mm for r in rows]
    nearestpair=minimum(p[3] for p in pairs)
    summary=joinpath(ROOT,"stage20_summary.txt")
    open(summary,"w") do io
        println(io,"STAGE 20 — GEOMETRIC QA (NOT ANATOMICAL VALIDATION)")
        println(io,"Channels: $(length(rows))")
        println(io,"Connected CZ scalp graph component vertices: $ncomp")
        @printf(io,"CZ-to-graph snap: %.3f mm\n",czsnap)
        @printf(io,"Local triangle distance estimate median/max: %.3f / %.3f mm\n",median(localgaps),maximum(localgaps))
        @printf(io,"Displacement vs Stage16 median/max: %.3f / %.3f mm\n",median(shifts),maximum(shifts))
        @printf(io,"Minimum pairwise Euclidean electrode spacing: %.3f mm\n",nearestpair)
        println(io,"Flagged sites ($(length(bad))): ", isempty(bad) ? "none" : join([r.label for r in bad],", "))
        for r in bad println(io,"  $(r.label): $(join(r.flags,"; "))") end
        println(io,"\nLocal triangle approximation uses triangles incident to nearest working vertices; it is not guaranteed global exact triangle distance.")
        println(io,"Stage 18 ear landmarks had ~17.7 mm snap gaps. C3/C4 anatomy remains uncertain.")
        println(io,"No clinical validation, real-subject landmark detection, or deformation generalization is established by these checks.")
    end
    println(read(summary,String))
    println("Saved: $csv")
    println("Saved: $summary")
end

function show_viewer(P,F,rows)
    GLMakie.activate!(inline=false)
    vertices=[Point3f(P[1,i],P[2,i],P[3,i]) for i in axes(P,2)]
    surface=GeometryBasics.Mesh(vertices,[GeometryBasics.TriangleFace{Int32}(f...) for f in F])
    fig=Figure(size=(1640,900),backgroundcolor=:white)
    ax1=Axis3(fig[1,1],title="A · Stage 16 baseline",aspect=:data,azimuth=pi/2,elevation=0.12)
    ax2=Axis3(fig[1,2],title="B · Stage 19 positions + Stage 20 QA",aspect=:data,azimuth=pi/2,elevation=0.12)
    for ax in (ax1,ax2)
        mesh!(ax,surface,color=RGBf(.72,.76,.81),shading=true)
        hidedecorations!(ax);hidespines!(ax)
    end
    old=[Point3f(r.prior...) for r in rows]
    new=[Point3f(r.position...) for r in rows]
    scatter!(ax1,old,color=:dodgerblue,markersize=13)
    scatter!(ax2,new,color=[isempty(r.flags) ? :dodgerblue : :orangered for r in rows],markersize=15)
    for r in rows
        if norm(r.position-r.prior)>1e-4
            lines!(ax2,[Point3f(r.prior...),Point3f(r.position...)],color=:orange,linewidth=3)
        end
        if !isempty(r.flags)
            text!(ax2,[Point3f(r.position...)],text=[r.label],color=:black,fontsize=15)
        end
    end
    controls=fig[2,1:2]=GridLayout()
    presets=(("Front",pi/2,0.12),("Side",0.0,0.16),("Back",-pi/2,0.12),
             ("Top",pi/2,pi/2-0.03),("Three-quarter",pi/4,0.30))
    for (j,(title,az,el)) in enumerate(presets)
        button=Button(fig,label=title);controls[1,j]=button
        on(button.clicks) do _
            for ax in (ax1,ax2)
                ax.azimuth[]=az;ax.elevation[]=el
            end
        end
    end
    savebutton=Button(fig,label="Save PNG");controls[1,6]=savebutton
    on(savebutton.clicks) do _
        path=joinpath(ROOT,"stage20_realistic_QA.png")
        save(path,fig)
        println("Saved screenshot: $path")
    end
    Label(fig[3,1:2],"Blue: positions not flagged · Red: QA flags · Orange lines: displacement since Stage 16 | Shared camera presets",fontsize=14)
    display(GLMakie.Screen(),fig)
end

function run()
    println("\n=== STAGE 20: REALISTIC STL 28-ELECTRODE GEOMETRY QA ===")
    file=joinpath(ROOT,"head_model","realistic_head.stl")
    isfile(file) || error("Missing realistic head STL: $file")
    current,prior,provenance=load_integrated()
    P,F=cluster_mesh(FileIO.load(file),affine();
                     voxel_mm=parse(Float64,get(ENV,"STAGE20_VOXEL_MM","2.5")))
    G=graph(P,F;z_floor=-25.0)
    rows,ncomp,pairs,czsnap=run_checks(P,F,G,current,prior,provenance)
    write_qa(rows,ncomp,pairs,czsnap)
    show_viewer(P,F,rows)
end

run()
end
