module Stage17RealisticSTL
using FileIO, MeshIO, GeometryBasics, GLMakie
using LinearAlgebra, Statistics, DelimitedFiles, NearestNeighbors, TOML, Printf

const ROOT = @__DIR__
const ROUTES = (("central", "C3", "CZ", "C4"),
                ("frontal", "F3", "FZ", "F4"),
                ("parietal", "P3", "PZ", "P4"))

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

function viewer(P,F,old,new,changed,oldroutes,newroutes)
    GLMakie.activate!(inline=false)
    meshpoints=[Point3f(P[1,i],P[2,i],P[3,i]) for i in axes(P,2)]
    surface=GeometryBasics.Mesh(meshpoints,[GeometryBasics.TriangleFace{Int32}(f...) for f in F])
    fig=Figure(size=(1660,900),backgroundcolor=:white)
    ax1=Axis3(fig[1,1],title="A · Stage 16 original projection",aspect=:data,azimuth=pi/2,elevation=0.25)
    ax2=Axis3(fig[1,2],title="B · Stage 16 new sites + STL scalp paths",aspect=:data,azimuth=pi/2,elevation=0.25)
    for ax in (ax1,ax2)
        mesh!(ax,surface,color=RGBf(0.73,0.77,0.82),shading=true)
        hidedecorations!(ax);hidespines!(ax)
    end
    labels=sort(collect(keys(new)))
    scatter!(ax1,[Point3f(old[k]...) for k in labels],color=:dodgerblue,markersize=13)
    scatter!(ax2,[Point3f(new[k]...) for k in labels],
             color=[k in changed ? :orange : :dodgerblue for k in labels],markersize=13)
    for k in sort(collect(changed))
        text!(ax2,[Point3f(new[k]...)],text=[k],fontsize=13,color=:black)
    end
    colors=Dict("central"=>:crimson,"frontal"=>:limegreen,"parietal"=>:mediumpurple)
    for (region,ids) in newroutes
        color=colors[region]
        points=[Point3f(P[1,i],P[2,i],P[3,i]) for i in ids]
        lines!(ax2,points,color=color,linewidth=4)
    end
    grid=fig[2,1:2]=GridLayout()
    presets=(("Front",pi/2,0.12),("Side",0.0,0.20),("Back",-pi/2,0.12),
             ("Top",pi/2,pi/2-0.03),("Three-quarter",pi/4,0.37))
    for (i,(name,az,el)) in enumerate(presets)
        b=Button(fig,label=name);grid[1,i]=b
        on(b.clicks) do _
            for ax in (ax1,ax2)
                ax.azimuth[]=az;ax.elevation[]=el
            end
        end
    end
    savebutton=Button(fig,label="Save PNG");grid[1,6]=savebutton
    on(savebutton.clicks) do _
        dest=joinpath(ROOT,"stage17_realistic_stl_view.png")
        save(dest,fig);println("Saved screenshot: $dest")
    end
    Label(fig[3,1:2],"Solid STL-derived mesh · blue: old/unchanged · orange: changed · scalp paths: red central, green frontal, purple parietal",fontsize=15)
    display(GLMakie.Screen(),fig)
end

function run()
    stl=joinpath(ROOT,"head_model","realistic_head.stl")
    isfile(stl)||error("Missing STL: $stl")
    old,new,changed=electrodes()
    println("\n=== STAGE 17: CONNECTED REALISTIC-STL SCALP GRAPH ===")
    println("Using Stage 16 candidates for $(length(new)) channels; $(length(changed)) changed")
    voxel=parse(Float64,get(ENV,"STAGE17_VOXEL_MM","2.5"))
    voxel>0||error("Voxel size must be positive")
    A=affine();raw=FileIO.load(stl)
    P,F=cluster_mesh(raw,A;voxel_mm=voxel)
    G=graph(P,F)
    opaths,ostats=route_data(P,G,old)
    npaths,nstats=route_data(P,G,new)
    for r in nstats
        @printf("%-10s STL path %.1f mm | left/right %.1f / %.1f mm | max snap %.2f mm\n",
                r.region,r.arc,r.left,r.right,r.snap)
    end
    file=joinpath(ROOT,"stage17_realistic_stl_paths.csv")
    write_metrics(file,(("original",ostats),("updated",nstats)))
    println("Saved: $file")
    println("This tests geodesic-style routes on a REALISTIC-STL-DERIVED mesh; it does not infer new electrodes.")
    viewer(P,F,old,new,changed,opaths,npaths)
end

run()
end
