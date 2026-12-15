module ScalpGeodesicBenchmark
using LinearAlgebra, Statistics, DelimitedFiles, Printf
using NearestNeighbors

const ROOT = @__DIR__

function read_obj(path)
    xyz = NTuple{3,Float64}[]
    tri = NTuple{3,Int}[]
    open(path) do io
        for line in eachline(io)
            if startswith(line, "v ")
                parts = split(line)
                push!(xyz, (parse(Float64, parts[2]), parse(Float64, parts[3]), parse(Float64, parts[4])))
            elseif startswith(line, "f ")
                parts = split(line)
                indices = ntuple(j -> parse(Int, split(parts[j+1], '/')[1]), 3)
                push!(tri, indices)
            end
        end
    end
    isempty(xyz) && error("No OBJ vertices in $path")
    isempty(tri) && error("No OBJ triangles in $path")
    V = Matrix{Float64}(undef, 3, length(xyz))
    for (i,p) in enumerate(xyz)
        V[:,i] .= p
    end
    return V,tri
end

# Read the three standard fsaverage fiducials (FIF coordinates are meters).
be_i32(io) = Int(reinterpret(Int32, ntoh(read(io, UInt32))))
be_f32(io) = Float64(reinterpret(Float32, ntoh(read(io, UInt32))))
function read_fiducials(path)
    fid = Dict{String,Vector{Float64}}()
    open(path) do io
        while Base.position(io) + 16 <= filesize(path)
            kind = be_i32(io)
            typ  = be_i32(io)
            size = be_i32(io)
            nxt  = be_i32(io)
            0 <= size <= 10000000 || error("Invalid FIF tag size: $size")
            data = IOBuffer(read(io,size))
            if kind == 213 && typ == 33 && size == 20
                point_kind = be_i32(data)
                ident = be_i32(data)
                xyz = [be_f32(data), be_f32(data), be_f32(data)] .* 1000.0
                if point_kind == 1 && ident in (1,2,3)
                    fid[Dict(1=>"LPA",2=>"NAS",3=>"RPA")[ident]] = xyz
                end
            end
            nxt == -1 && break
            nxt > 0 && seek(io,nxt)
        end
    end
    all(haskey(fid,k) for k in ("NAS","LPA","RPA")) || error("Could not read all fsaverage fiducials")
    return fid
end

# Construct undirected mesh-edge graph; edge weight = Euclidean edge length.
function mesh_graph(V, triangles)
    n = size(V,2)
    graph = [Tuple{Int,Float64}[] for _ in 1:n]
    seen = Set{Tuple{Int,Int}}()
    for (a,b,c) in triangles
        for (u,v) in ((a,b),(b,c),(c,a))
            1 <= u <= n && 1 <= v <= n || error("Triangle index outside mesh")
            key = minmax(u,v)
            key in seen && continue
            push!(seen,key)
            w = norm(@view(V[:,u]) - @view(V[:,v]))
            push!(graph[u],(v,w))
            push!(graph[v],(u,w))
        end
    end
    return graph
end

# Small internal binary min-heap for Dijkstra, requiring no extra Julia packages.
function heappush!(heap::Vector{Tuple{Float64,Int}}, item::Tuple{Float64,Int})
    push!(heap,item)
    k = length(heap)
    while k > 1
        p = k ÷ 2
        heap[p][1] <= item[1] && break
        heap[k] = heap[p]
        k = p
    end
    heap[k] = item
end
function heappop!(heap::Vector{Tuple{Float64,Int}})
    top = heap[1]
    last = pop!(heap)
    isempty(heap) && return top
    k = 1
    n = length(heap)
    while 2k <= n
        child = 2k
        if child < n && heap[child+1][1] < heap[child][1]
            child += 1
        end
        heap[child][1] >= last[1] && break
        heap[k] = heap[child]
        k = child
    end
    heap[k] = last
    return top
end
function distances_from(graph, start::Int)
    dist = fill(Inf,length(graph))
    dist[start] = 0.0
    heap = Tuple{Float64,Int}[(0.0,start)]
    while !isempty(heap)
        d,u = heappop!(heap)
        d > dist[u] && continue
        for (v,w) in graph[u]
            trial = d + w
            if trial < dist[v]
                dist[v] = trial
                heappush!(heap,(trial,v))
            end
        end
    end
    return dist
end

function scenario_mesh(V, center, scenario)
    X = V .- reshape(center,3,1)
    if scenario == "original"
        return copy(V)
    elseif scenario == "larger_10pct"
        return reshape(center,3,1) .+ 1.10 .* X
    elseif scenario == "wider_15pct"
        return reshape(center,3,1) .+ reshape([1.15,1.0,1.0],3,1) .* X
    elseif scenario == "longer_12pct"
        return reshape(center,3,1) .+ reshape([1.0,1.12,1.0],3,1) .* X
    elseif scenario == "smooth_asymmetry"
        Q=copy(V)
        for i in axes(V,2)
            x,y,z=X[:,i]
            cap=1/(1+exp(-clamp(z/15.0,-30.0,30.0)))
            Q[1,i]+=7*cap*tanh(y/65)
            Q[2,i]+=5*cap*tanh(x/65)
            Q[3,i]+=3*cap*(x/90)^2
        end
        return Q
    end
    error("Unknown scenario")
end

function run()
    mesh_path=joinpath(ROOT,"bem","scalp_mesh.obj")
    electrodes_path=joinpath(ROOT,"bem","electrodes_mapped.csv")
    fid_path=joinpath(ROOT,"bem","fsaverage-fiducials.fif")
    for path in (mesh_path,electrodes_path,fid_path)
        isfile(path) || error("Missing file: $path. Run map_electrodes.jl first if necessary.")
    end
    V,F=read_obj(mesh_path)
    raw,_=readdlm(electrodes_path,',',Any,'\n';header=true)
    labels=uppercase.(strip.(string.(raw[:,1])))
    E=permutedims(Float64.(raw[:,2:4]))
    fid=read_fiducials(fid_path)
    # Use electrode template positions merely to define reference points on the graph.
    # The earlier output coordinates include a 2 mm display lift, so we snap to mesh.
    anchors=Dict{String,Vector{Float64}}(labels[i] => E[:,i] for i in eachindex(labels))
    for key in ("NAS","LPA","RPA")
        anchors[key]=fid[key]
    end
    # These are reference scalp PATHS, not exact standardized 10-20 geodesic arcs.
    pairs=[("NAS","FZ"),("FZ","CZ"),("CZ","PZ"),
           ("CZ","C3"),("CZ","C4"),("CZ","LPA"),("CZ","RPA"),
           ("PZ","O1"),("PZ","O2")]
    for (a,b) in pairs
        haskey(anchors,a) && haskey(anchors,b) || error("Missing montage channel $a or $b")
    end
    tree=KDTree(V)
    snapped=Dict(k=>knn(tree,p,1,true)[1][1] for (k,p) in anchors)
    for k in ("NAS","LPA","RPA")
        gap=norm(V[:,snapped[k]]-anchors[k])
        @printf("%s reference-to-mesh snap gap: %.2f mm\n",k,gap)
    end
    @printf("Using fsaverage scalp graph: %d vertices, %d triangles.\n",size(V,2),length(F))
    center=vec(mean(V;dims=2))
    scenarios=("original","larger_10pct","wider_15pct","longer_12pct","smooth_asymmetry")
    results=Dict{String,Vector{Float64}}()
    out=joinpath(ROOT,"scalp_geodesic_benchmark.csv")
    open(out,"w") do io
        println(io,"scenario,from,to,geodesic_mm,reference_geodesic_mm,ratio_to_original,straight_line_mm")
        for scenario in scenarios
            W=scenario_mesh(V,center,scenario)
            graph=mesh_graph(W,F)
            cache=Dict{String,Vector{Float64}}()
            lengths=Float64[]
            for (a,b) in pairs
                if !haskey(cache,a)
                    cache[a]=distances_from(graph,snapped[a])
                end
                da=cache[a][snapped[b]]
                isfinite(da) || error("Mesh disconnected between $a and $b")
                push!(lengths,da)
            end
            if scenario=="original"
                results[scenario]=copy(lengths)
            end
            base=results["original"]
            @printf("%-19s  median path ratio = %.4f   range [%.4f, %.4f]\n",
                    scenario,median(lengths ./ base),minimum(lengths ./ base),maximum(lengths ./ base))
            for (i,(a,b)) in enumerate(pairs)
                straight=norm(W[:,snapped[a]]-W[:,snapped[b]])
                @printf(io,"%s,%s,%s,%.6f,%.6f,%.6f,%.6f\n",
                        scenario,a,b,lengths[i],base[i],lengths[i]/base[i],straight)
            end
        end
    end
    println("Saved: ",out)
    println("NOTE: Mesh-edge geodesics approximate scalp distances; this does NOT infer new electrode sites.")
    println("NOTE: Original vertex identities are reused only to track synthetic benchmark anchors.")
    println("Next: landmark detection/metadata + true surface-proportional 10-20 positioning.")
end
run()
end # module
