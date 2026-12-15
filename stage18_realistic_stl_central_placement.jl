module Stage18RealisticSTL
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

function visualize(P,F,old,stage16,stage18,paths)
    GLMakie.activate!(inline=false)
    verts=[Point3f(P[1,i],P[2,i],P[3,i]) for i in axes(P,2)]
    surface=GeometryBasics.Mesh(verts,[GeometryBasics.TriangleFace{Int32}(f...) for f in F])
    fig=Figure(size=(1580,850),backgroundcolor=:white)
    ax1=Axis3(fig[1,1],title="A · Stage 16 (transferred C3/C4)",aspect=:data,azimuth=pi/2,elevation=0.20)
    ax2=Axis3(fig[1,2],title="B · Stage 18 (STL-derived C3/C4)",aspect=:data,azimuth=pi/2,elevation=0.20)
    for ax in (ax1,ax2)
        mesh!(ax,surface,color=RGBf(.70,.75,.80),shading=true)
        hidedecorations!(ax);hidespines!(ax)
    end
    labels=sort(collect(keys(stage16)))
    scatter!(ax1,[Point3f(stage16[k]...) for k in labels],color=:dodgerblue,markersize=12)
    scatter!(ax2,[Point3f(stage18[k]...) for k in labels],color=[k in ("C3","C4") ? :orange : :dodgerblue for k in labels],markersize=12)
    for k in ("C3","C4","CZ")
        text!(ax1,[Point3f(stage16[k]...)],text=[k],fontsize=14,color=:black)
        text!(ax2,[Point3f(stage18[k]...)],text=[k],fontsize=14,color=:black)
    end
    for (name,path,color) in (("LPA→Cz",paths[1],:crimson),("Cz→RPA",paths[2],:darkgreen))
        lines!(ax2,[Point3f(P[1,i],P[2,i],P[3,i]) for i in path],color=color,linewidth=4)
    end
    # Show the previous location faintly for the two changed sites.
    scatter!(ax2,[Point3f(stage16[k]...) for k in ("C3","C4")],color=(:dodgerblue,0.45),markersize=17)
    controls=fig[2,1:2]=GridLayout()
    presets=(("Front",pi/2,0.12),("Side",0.0,0.2),("Back",-pi/2,0.12),("Top",pi/2,pi/2-0.03),("Three-quarter",pi/4,0.35))
    for (i,(name,az,el)) in enumerate(presets)
        b=Button(fig,label=name);controls[1,i]=b
        on(b.clicks) do _
            for ax in (ax1,ax2)
                ax.azimuth[]=az;ax.elevation[]=el
            end
        end
    end
    b=Button(fig,label="Save PNG");controls[1,6]=b
    on(b.clicks) do _
        path=joinpath(ROOT,"stage18_realistic_central_comparison.png")
        save(path,fig);println("Saved screenshot: $path")
    end
    Label(fig[3,1:2],"Blue: Stage 16 sites · Orange: STL-computed C3/C4 · Red/green: STL routes (ear landmarks are metadata)",fontsize=14)
    display(GLMakie.Screen(),fig)
end

function run()
    println("\n=== STAGE 18: RECOMPUTE C3 AND C4 ON REALISTIC STL ===")
    for f in (joinpath(ROOT,"head_model","realistic_head.stl"),joinpath(ROOT,"registration_scalp_refined.toml"),joinpath(ROOT,"stage16_realistic_head_candidates.csv"),joinpath(ROOT,"bem","fsaverage-fiducials.fif"))
        isfile(f)||error("Missing required file: $f")
    end
    old,stage16,_=electrodes()
    A=affine()
    P,F=cluster_mesh(FileIO.load(joinpath(ROOT,"head_model","realistic_head.stl")),A;
                     voxel_mm=parse(Float64,get(ENV,"STAGE18_VOXEL_MM","2.5")))
    G=graph(P,F;z_floor=-25.0)
    fid=read_fiducials(joinpath(ROOT,"bem","fsaverage-fiducials.fif"))
    # CZ comes from our existing Stage 16 midline candidate and is a supplied
    # anchor. C3/C4 do NOT use either Stage 16 candidate as input.
    cz,gapcz=vertex_near(P,G,stage16["CZ"])
    component=component_mask(G,cz)
    @printf("Connected scalp component: %d / %d vertices\n",count(component),length(component))
    lpa,gapl=nearest_in_component(P,component,fid["LPA"])
    rpa,gapr=nearest_in_component(P,component,fid["RPA"])
    pl,ll=shortest_path(G,lpa,cz)
    pr,lr=shortest_path(G,cz,rpa)
    isempty(pl) && error("No LPA→Cz scalp path; inspect STL mesh connectivity")
    isempty(pr) && error("No Cz→RPA scalp path; inspect STL mesh connectivity")
    # Left and right fractions match the Stage 12 anchored prototype: C3 at
    # 60% of the left half, C4 at 40% of the right half.
    C3=point_at(P,pl,0.60);C4=point_at(P,pr,0.40)
    stage18=copy(stage16)
    stage18["C3"]=C3;stage18["C4"]=C4
    @printf("Supplied LPA/RPA → working-surface snap gaps: %.2f / %.2f mm\n",gapl,gapr)
    @printf("Stage16 CZ → scalp graph snap gap: %.2f mm\n",gapcz)
    @printf("Realistic STL LPA→Cz→RPA path: %.2f mm (left %.2f, right %.2f)\n",ll+lr,ll,lr)
    for label in ("C3","C4")
        @printf("%-2s Stage16 → Stage18 displacement = %.2f mm; new XYZ = (%.2f, %.2f, %.2f) mm\n",label,norm(stage16[label]-stage18[label]),stage18[label]...)
    end
    file=joinpath(ROOT,"stage18_realistic_central_candidates.csv")
    open(file,"w") do io
        println(io,"label,stage16_x_mm,stage16_y_mm,stage16_z_mm,stage18_x_mm,stage18_y_mm,stage18_z_mm,displacement_mm,source")
        for k in sort(collect(keys(stage18)))
            a=stage16[k];b=stage18[k]
            @printf(io,"%s,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%s\n",k,a...,b...,norm(a-b),k in ("C3","C4") ? "STL_half_arc" : "unchanged_stage16")
        end
    end
    println("Saved: $file")
    if max(gapl,gapr)>20
        @warn "Ear landmarks are >20 mm from the retained scalp graph. C3/C4 are exploratory and should NOT be interpreted as verified 10-20 sites."
    end
    if C3[1]>=C4[1]
        @warn "C3/C4 left-right ordering failed. Inspect registration and graph."
    end
    println("CAUTION: Only C3/C4 are newly inferred on STL; CZ and anatomical ear metadata still come from fsaverage registration.")
    println("The full realistic head is unchanged; mesh reduction is only a working copy.")
    visualize(P,F,old,stage16,stage18,(pl,pr))
end

run()
end
