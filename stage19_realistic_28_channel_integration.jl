module Stage19RealisticIntegration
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


function load_stage18()
    file=joinpath(ROOT,"stage18_realistic_central_candidates.csv")
    isfile(file) || error("Missing Stage 18 file: $file. Run Stage 18 first.")
    raw,hdr=readdlm(file,',',Any,'\n';header=true)
    cols=Dict(strip(string(v))=>i for (i,v) in enumerate(vec(hdr)))
    result=Dict{String,Vector{Float64}}()
    for i in axes(raw,1)
        label=uppercase(strip(string(raw[i,cols["label"]])))
        result[label]=[Float64(raw[i,cols[k]]) for k in ("stage18_x_mm","stage18_y_mm","stage18_z_mm")]
    end
    result
end

# Small errors can occur because Stage 18 creates positions along graph edges,
# whereas the nearest-vertex test uses only vertices (not triangle interiors).
function qa(P,G,positions)
    valid=[i for i in axes(P,2) if P[3,i] >= -25.0 && !isempty(G[i])]
    tree=KDTree(P[:,valid])
    rows=NamedTuple[]
    for name in sort(collect(keys(positions)))
        p=positions[name]
        idx,gap=nn(tree,p)
        near=valid[idx]
        push!(rows,(label=name,gap=gap,nearest_vertex=near,nearest_z=P[3,near],
                    side_ok=!(name in ("C3","F3","P3") && p[1]>=0 ||
                              name in ("C4","F4","P4") && p[1]<=0)))
    end
    rows
end

function plot_panel!(ax,P,mesh,sites,labels,baseline;changed=false)
    mesh!(ax,mesh,color=RGBf(.72,.76,.81),shading=true)
    # Most source positions are blue. Only Stage18 C3/C4 change on the right.
    scatter!(ax,[Point3f(sites[k]...) for k in labels],
             color=[changed && k in ("C3","C4") ? :darkorange : :dodgerblue for k in labels],
             markersize=12)
    if changed
        scatter!(ax,[Point3f(baseline[k]...) for k in ("C3","C4")],
                 color=(:dodgerblue,0.5),markersize=16)
        for k in ("C3","C4")
            lines!(ax,[Point3f(baseline[k]...),Point3f(sites[k]...)],
                   color=:darkorange,linewidth=3)
        end
    end
    for k in ("C3","C4","CZ","F3","F4","P3","P4","FZ","PZ")
        haskey(sites,k) && text!(ax,[Point3f(sites[k]...)],text=[k],fontsize=12,color=:black)
    end
    hidedecorations!(ax);hidespines!(ax)
end

function show_viewer(P,F,baseline,updated,labels)
    GLMakie.activate!(inline=false)
    verts=[Point3f(P[1,i],P[2,i],P[3,i]) for i in axes(P,2)]
    surface=GeometryBasics.Mesh(verts,[GeometryBasics.TriangleFace{Int32}(f...) for f in F])
    fig=Figure(size=(1660,910),backgroundcolor=:white)
    ax1=Axis3(fig[1,1],title="A · Stage 16 (28 sites)",aspect=:data,
              azimuth=pi/2,elevation=0.12)
    ax2=Axis3(fig[1,2],title="B · Stage 19 (Stage 18 C3/C4 integrated)",aspect=:data,
              azimuth=pi/2,elevation=0.12)
    plot_panel!(ax1,P,surface,baseline,labels,baseline)
    plot_panel!(ax2,P,surface,updated,labels,baseline;changed=true)
    controls=fig[2,1:2]=GridLayout()
    presets=(("Front",pi/2,0.12),("Side",0.0,0.16),
             ("Back",-pi/2,0.12),("Top",pi/2,pi/2-0.03),
             ("Three-quarter",pi/4,0.30))
    for (j,(title,az,el)) in enumerate(presets)
        b=Button(fig,label=title);controls[1,j]=b
        on(b.clicks) do _
            for ax in (ax1,ax2)
                ax.azimuth[]=az
                ax.elevation[]=el
            end
        end
    end
    b=Button(fig,label="Save PNG");controls[1,6]=b
    on(b.clicks) do _
        path=joinpath(ROOT,"stage19_realistic_28_channels.png")
        save(path,fig)
        println("Saved screenshot: $path")
    end
    Label(fig[3,1:2],
          "28 channels · Orange: STL-route C3/C4 only · Blue: unchanged Stage16 sites · Transparent blue: prior C3/C4",
          fontsize=14)
    display(GLMakie.Screen(),fig)
end

function run()
    println("\n=== STAGE 19: REALISTIC STL / 28-CHANNEL INTEGRATION ===")
    needed=(joinpath(ROOT,"head_model","realistic_head.stl"),
            joinpath(ROOT,"registration_scalp_refined.toml"),
            joinpath(ROOT,"stage16_realistic_head_candidates.csv"),
            joinpath(ROOT,"stage18_realistic_central_candidates.csv"))
    for f in needed
        isfile(f) || error("Missing required file: $f")
    end
    old,base,changed=electrodes()
    result=load_stage18()
    labels=sort(collect(keys(base)))
    length(labels)==28 || @warn "Expected 28 channels; found $(length(labels))"
    Set(keys(base))==Set(keys(result)) || error("Stage16/Stage18 channel labels differ")
    shifted=[k for k in labels if norm(base[k]-result[k])>1e-4]
    unexpected=setdiff(shifted,["C3","C4"])
    isempty(unexpected) || error("Stage18 unexpectedly changed: $(join(unexpected,", "))")
    println("Loaded $(length(labels)) electrodes; changed in Stage18: $(join(shifted,", "))")
    P,F=cluster_mesh(FileIO.load(needed[1]),affine();
                     voxel_mm=parse(Float64,get(ENV,"STAGE19_VOXEL_MM","2.5")))
    G=graph(P,F;z_floor=-25.0)
    cz,gapcz=vertex_near(P,G,result["CZ"])
    component=component_mask(G,cz)
    @printf("Connected CZ scalp component: %d / %d simplified vertices\n",count(component),size(P,2))
    @printf("CZ → graph nearest vertex: %.2f mm\n",gapcz)
    rows=qa(P,G,result)
    out=joinpath(ROOT,"stage19_realistic_28_channels.csv")
    open(out,"w") do io
        println(io,"label,x_mm,y_mm,z_mm,source,stage16_x_mm,stage16_y_mm,stage16_z_mm,stage16_to_final_mm,nearest_graph_vertex_gap_mm")
        for k in labels
            # Source class carefully distinguishes direct STL methods and
            # inherited montage. A change in visualized position is not validation.
            source=k in ("C3","C4") ? "STL_half_arc_experimental" :
                   k in changed ? "fsaverage_geometry_projected_to_STL" :
                   "registered_montage_projected_to_STL"
            a=base[k];b=result[k]
            row=only(filter(r->r.label==k,rows))
            @printf(io,"%s,%.5f,%.5f,%.5f,%s,%.5f,%.5f,%.5f,%.5f,%.5f\n",
                    k,b...,source,a...,norm(b-a),row.gap)
        end
    end
    outqa=joinpath(ROOT,"stage19_integration_QA.csv")
    open(outqa,"w") do io
        println(io,"label,nearest_vertex_gap_mm,nearest_vertex_z_mm,side_check")
        for row in rows
            @printf(io,"%s,%.5f,%.5f,%s\n",row.label,row.gap,row.nearest_z,row.side_ok ? "PASS" : "FAIL")
        end
    end
    gaps=[r.gap for r in rows]
    @printf("Nearest working-graph VERTEX gap median/max: %.2f / %.2f mm\n",median(gaps),maximum(gaps))
    println("Lateral order checks: $(count(r->r.side_ok,rows)) / $(length(rows)) PASS (basic x-sign only)")
    println("Source counts: STL-derived = 2; fsaverage geometry projected = $(length(changed)-2); ",
            "registered/inherited = $(length(labels)-length(changed))")
    println("Saved: $out")
    println("Saved: $outqa")
    println("WARNING: LPA/RPA snapped ~17.7 mm to the working scalp in Stage18; ",
            "C3/C4 remain experimental pending anatomical landmark validation.")
    println("WARNING: Nearest-vertex gaps do not equal point-to-triangle distances.")
    println("Viewer panels use identical initial camera settings and camera preset buttons.")
    show_viewer(P,F,base,result,labels)
end

run()
end
