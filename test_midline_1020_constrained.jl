module Midline1020Constrained
using LinearAlgebra, Statistics, DelimitedFiles, Printf
using NearestNeighbors

const ROOT = @__DIR__

function read_obj(path)
    verts=NTuple{3,Float64}[]
    tris=NTuple{3,Int}[]
    for line in eachline(path)
        if startswith(line,"v ")
            v=split(line)
            push!(verts,(parse(Float64,v[2]),parse(Float64,v[3]),parse(Float64,v[4])))
        elseif startswith(line,"f ")
            v=split(line)
            push!(tris,ntuple(j->parse(Int,split(v[j+1],'/')[1]),3))
        end
    end
    isempty(verts) && error("No OBJ vertices")
    isempty(tris) && error("No OBJ faces")
    V=Matrix{Float64}(undef,3,length(verts))
    for (i,p) in enumerate(verts); V[:,i].=p; end
    return V,tris
end

be_i32(io)=Int(reinterpret(Int32,ntoh(read(io,UInt32))))
be_f32(io)=Float64(reinterpret(Float32,ntoh(read(io,UInt32))))
function read_fiducials(path)
    fid=Dict{String,Vector{Float64}}()
    open(path) do io
        while Base.position(io)+16 <= filesize(path)
            kind=be_i32(io); typ=be_i32(io); sz=be_i32(io); nxt=be_i32(io)
            0 <= sz <= 10000000 || error("Invalid FIF size")
            data=IOBuffer(read(io,sz))
            if kind==213 && typ==33 && sz==20
                kindpt=be_i32(data); ident=be_i32(data)
                xyz=[be_f32(data),be_f32(data),be_f32(data)] .* 1000
                if kindpt==1 && ident in (1,2,3)
                    fid[Dict(1=>"LPA",2=>"NAS",3=>"RPA")[ident]]=xyz
                end
            end
            nxt==-1 && break
            nxt>0 && seek(io,nxt)
        end
    end
    all(haskey(fid,k) for k in ("NAS","LPA","RPA")) || error("Missing fiducials")
    return fid
end

function edge_graph(V,F)
    G=[Tuple{Int,Float64}[] for _ in axes(V,2)]
    seen=Set{Tuple{Int,Int}}()
    for (a,b,c) in F
        for (u,v) in ((a,b),(b,c),(c,a))
            k=minmax(u,v)
            k in seen && continue
            push!(seen,k)
            w=norm(V[:,u]-V[:,v])
            push!(G[u],(v,w)); push!(G[v],(u,w))
        end
    end
    G
end

function heappush!(h,item)
    push!(h,item); k=length(h)
    while k>1
        p=k÷2
        h[p][1]<=item[1] && break
        h[k]=h[p]; k=p
    end
    h[k]=item
end
function heappop!(h)
    top=h[1]; last=pop!(h)
    isempty(h) && return top
    k=1; n=length(h)
    while 2k<=n
        child=2k
        if child<n && h[child+1][1]<h[child][1]; child+=1; end
        h[child][1]>=last[1] && break
        h[k]=h[child];k=child
    end
    h[k]=last
    top
end
# Regularize the Dijkstra travel cost to avoid cutting laterally across the scalp.
# lambda = 0 recovers the shortest 3D mesh-edge path.
# This is a geometric mid-sagittal PRIOR, not an anatomically measured electrode.
function shortest_path(G,src,dst,V,centerx; lambda=15.0, width_mm=15.0)
    d=fill(Inf,length(G)); parent=zeros(Int,length(G))
    d[src]=0.0; h=Tuple{Float64,Int}[(0.0,src)]
    while !isempty(h)
        du,u=heappop!(h)
        du>d[u] && continue
        u==dst && break
        for (v,w) in G[u]
            lateral=(abs(V[1,u]-centerx)+abs(V[1,v]-centerx))/2
            # Positive edge costs retain Dijkstra's correctness.
            cost=w*(1.0+lambda*(lateral/width_mm)^2)
            alt=du+cost
            if alt<d[v]
                d[v]=alt;parent[v]=u;heappush!(h,(alt,v))
            end
        end
    end
    isfinite(d[dst]) || error("Mesh disconnected")
    path=[dst]
    while path[end]!=src
        p=parent[path[end]]
        p>0 || error("Could not reconstruct shortest path")
        push!(path,p)
    end
    reverse!(path)
    path, sum(norm(V[:,path[i+1]]-V[:,path[i]]) for i in 1:length(path)-1)
end

function at_fraction(V,path,f)
    length(path)>1 || error("Arc needs >=2 vertices")
    L=[norm(V[:,path[i+1]]-V[:,path[i]]) for i in 1:length(path)-1]
    target=f*sum(L)
    acc=0.0
    for i in eachindex(L)
        if target<=acc+L[i] || i==length(L)
            u=clamp((target-acc)/max(L[i],eps()),0.0,1.0)
            return (1-u).*V[:,path[i]] .+ u.*V[:,path[i+1]]
        end
        acc+=L[i]
    end
    error("Failed arc fraction")
end

function run()
    mesh_path=joinpath(ROOT,"bem","scalp_mesh.obj")
    fif_path=joinpath(ROOT,"bem","fsaverage-fiducials.fif")
    csv_path=joinpath(ROOT,"bem","electrodes_mapped.csv")
    for p in (mesh_path,fif_path,csv_path)
        isfile(p) || error("Missing file: $p")
    end
    V,F=read_obj(mesh_path)
    fid=read_fiducials(fif_path)
    tree=KDTree(V)
    near(p)=knn(tree,p,1,true)[1][1]
    nas=near(fid["NAS"])
    centerx=(fid["LPA"][1]+fid["RPA"][1])/2
    centery=(fid["LPA"][2]+fid["RPA"][2])/2
    # Crown waypoint from shape alone (NOT a Cz electrode measurement).
    crown_candidates=findall(i->abs(V[1,i]-centerx)<12 && abs(V[2,i]-centery)<65,axes(V,2))
    isempty(crown_candidates) && error("Cannot estimate crown; inspect orientation")
    crown=crown_candidates[argmax(V[3,crown_candidates])]
    # Approximate inion from posterior midline at roughly nasion height.
    # This is deliberately flagged as an UNVALIDATED proxy.
    zref=fid["NAS"][3]
    ini_candidates=findall(i->abs(V[1,i]-centerx)<12 && abs(V[3,i]-zref)<15 && V[2,i]<centery-25,axes(V,2))
    isempty(ini_candidates) && error("Cannot infer inion proxy; need actual inion landmark")
    ini=ini_candidates[argmin(V[2,ini_candidates])]
    G=edge_graph(V,F)
    # Fixed geometric constraint: do not tune on the montage test electrodes.
    lambda=15.0
    width_mm=15.0
    p1,l1=shortest_path(G,nas,crown,V,centerx;lambda,width_mm)
    p2,l2=shortest_path(G,crown,ini,V,centerx;lambda,width_mm)
    path=vcat(p1,p2[2:end])
    L=l1+l2
    @printf("Mesh: %d vertices, %d triangles\n",size(V,2),length(F))
    @printf("NAS snap distance: %.2f mm\n",norm(V[:,nas]-fid["NAS"]))
    @printf("Crown proxy: vertex %d; inion proxy: vertex %d\n",crown,ini)
    @printf("Estimated NAS-to-INI midline arc: %.2f mm\n",L)
    @printf("Crown occurs at %.1f%% of path\n",100*l1/L)
    lateral=abs.(V[1,path] .- centerx)
    @printf("Sagittal plane x = %.2f mm; median/max path lateral deviation = %.2f / %.2f mm\n",centerx,median(lateral),maximum(lateral))
    @printf("Constrained Dijkstra parameters: lambda=%.1f, width=%.1f mm\n",lambda,width_mm)
    println("NOTE: inion and crown are geometry-derived proxies, not verified anatomical landmarks.")
    data,_=readdlm(csv_path,',',Any,'\n';header=true)
    labels=uppercase.(strip.(string.(data[:,1])))
    xyz=permutedims(Float64.(data[:,2:4]))
    ref=Dict(labels[i]=>xyz[:,i] for i in eachindex(labels))
    out=joinpath(ROOT,"midline_1020_constrained_candidates.csv")
    errs=Float64[]
    fractions=[("FPZ",0.10),("FZ",0.30),("CZ",0.50),("PZ",0.70),("OZ",0.90)]
    open(out,"w") do io
        println(io,"label,fraction,x_mm,y_mm,z_mm,reference_difference_mm,reference_available")
        for (label,f) in fractions
            p=at_fraction(V,path,f)
            have=haskey(ref,label)
            err=have ? norm(p-ref[label]) : NaN
            have && push!(errs,err)
            @printf("%-4s %2.0f%%  (%.1f, %.1f, %.1f) mm",label,100*f,p...)
            if have; @printf("  vs montage: %.2f mm\n",err)
            else; println("  (no reference channel for comparison)"); end
            @printf(io,"%s,%.2f,%.6f,%.6f,%.6f,%.6f,%s\n",label,f,p...,err,string(have))
        end
    end
    println("Saved: ",out)
    !isempty(errs) && @printf("Median difference against available template channels: %.2f mm\n",median(errs))
    println("These are midline path CANDIDATES only, not validated clinical 10-20 locations.")
    println("Reference montage is used for evaluation ONLY, not as Dijkstra guidance.")
    println("Caution: inion remains unverified; shortest mesh path is not a measured nasion-inion tape arc.")
    println("Large differences can reflect heuristic landmarks, shortest-path geometry, or the template itself.")
end

run()
end # module
