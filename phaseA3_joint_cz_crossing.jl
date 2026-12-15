module PhaseA3JointCz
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


# Dijkstra distance maps with predecessors: allows testing many possible
# crossing points without rerunning four shortest-path searches per candidate.
function dijkstra_map(G,P,src;axis::Int,plane::Float64,width::Float64,lambda::Float64)
    n=length(G)
    dist=fill(Inf,n);prev=zeros(Int,n)
    dist[src]=0.0
    heap=Tuple{Float64,Int}[(0.0,src)]
    while !isempty(heap)
        du,u=heap_pop!(heap)
        du>dist[u]+1e-10 && continue
        for (v,len) in G[u]
            delta=0.5*(abs(P[axis,u]-plane)+abs(P[axis,v]-plane))
            c=du+len*(1+lambda*(delta/width)^2)
            if c<dist[v]
                dist[v]=c;prev[v]=u
                heap_push!(heap,(c,v))
            end
        end
    end
    dist,prev
end
function recover(prev,src,dst)
    ids=Int[]
    u=dst
    for _ in 1:(length(prev)+1)
        push!(ids,u)
        u==src && (reverse!(ids);return ids)
        u=prev[u]
        u==0 && return Int[]
    end
    error("Cycle in predecessor map")
end
function paths_for(P,prevs,roots,via)
    sg1=recover(prevs["NAS"],roots["NAS"],via)
    sg2=recover(prevs["INI"],roots["INI"],via)
    tr1=recover(prevs["LPA"],roots["LPA"],via)
    tr2=recover(prevs["RPA"],roots["RPA"],via)
    any(isempty, (sg1,sg2,tr1,tr2)) && return nothing
    sg=vcat(sg1,reverse(sg2)[2:end])
    tr=vcat(tr1,reverse(tr2)[2:end])
    sl=physical_length(P,sg1);sr=physical_length(P,sg2)
    tl=physical_length(P,tr1);trr=physical_length(P,tr2)
    (sag=sg,trans=tr,sfrac=sl/(sl+sr),tfrac=tl/(tl+trr),
     sl=sl,sr=sr,tl=tl,tr=trr,slen=sl+sr,tlen=tl+trr)
end

function view_phaseA3(P,F,fid,snapped,baseline,optimized,crown,bestid)
    GLMakie.activate!(inline=false)
    points=[Point3f(P[1,i],P[2,i],P[3,i]) for i in axes(P,2)]
    triangles=[GeometryBasics.TriangleFace{Int32}(t...) for t in F]
    fig=Figure(size=(1550,950),backgroundcolor=:white)
    ax=Axis3(fig[1,1],title="Phase A3 | Joint Cz candidate: old crown vs optimized crossing (provisional)",
        aspect=:data,azimuth=pi/4,elevation=0.26)
    mesh!(ax,GeometryBasics.Mesh(points,triangles),color=RGBf(.71,.75,.80),shading=true)
    hidedecorations!(ax);hidespines!(ax)
    oldplots=Any[];newplots=Any[]
    for (ids,c) in ((baseline.sag,:indianred3),(baseline.trans,:lightskyblue3))
        push!(oldplots,lines!(ax,[Point3f(P[:,i]...) for i in ids],color=c,linewidth=5))
    end
    for (ids,c) in ((optimized.sag,:crimson),(optimized.trans,:royalblue))
        push!(newplots,lines!(ax,[Point3f(P[:,i]...) for i in ids],color=c,linewidth=7))
    end
    scatter!(ax,[Point3f(P[:,crown]...)],color=:gold,markersize=24)
    scatter!(ax,[Point3f(P[:,bestid]...)],color=:limegreen,markersize=24)
    names=["NAS","INI","LPA","RPA"]
    scatter!(ax,[Point3f(fid[k]...) for k in names],color=:magenta,markersize=17)
    scatter!(ax,[Point3f(snapped[k].p...) for k in names],color=:darkorange,markersize=11)
    labelpos=[Point3f(P[:,crown]...),Point3f(P[:,bestid]...)]
    t1=text!(ax,labelpos,text=["Old crown","Joint Cz candidate"],fontsize=17,color=:black)
    # Points only along the optimized sagittal arc; no actual EEG placement validated.
    fractions=(.1,.3,.5,.7,.9)
    fps=[Point3f(point_on_path(P,optimized.sag,f)...) for f in fractions]
    scatter!(ax,fps,color=:yellow,strokecolor=:black,strokewidth=1,markersize=14)
    t2=text!(ax,fps,text=["10%","30%","50%","70%","90%"],fontsize=13,color=:black)
    controls=fig[2,1]=GridLayout()
    cameras=(("Front",pi/2,.12),("Side",0.,.15),("Back",-pi/2,.12),
             ("Top",pi/2,pi/2-.03),("Three-quarter",pi/4,.30))
    for (i,(name,az,el)) in enumerate(cameras)
        b=Button(fig,label=name);controls[1,i]=b
        on(b.clicks) do _
            ax.azimuth[]=az;ax.elevation[]=el
        end
    end
    b=Button(fig,label="Toggle old arcs");controls[1,6]=b
    on(b.clicks) do _
        for pl in oldplots;pl.visible[]=!pl.visible[];end
    end
    b=Button(fig,label="Toggle new arcs");controls[1,7]=b
    on(b.clicks) do _
        for pl in newplots;pl.visible[]=!pl.visible[];end
    end
    b=Button(fig,label="Toggle labels");controls[1,8]=b
    on(b.clicks) do _
        t1.visible[]=!t1.visible[];t2.visible[]=!t2.visible[]
    end
    png=joinpath(ROOT,"phaseA3_joint_cz_comparison.png")
    b=Button(fig,label="Save PNG");controls[1,9]=b
    on(b.clicks) do _
        save(png,fig);println("Saved: $png")
    end
    Label(fig[3,1],"Old: muted red/blue | New: bright red/blue | Gold: highest-vertex crown | Green: joint crossing candidate | Magenta: provisional landmarks | Yellow: arc fractions",fontsize=13)
    display(fig)
    ACTIVE_VIEW[]=fig
    try
        save(png,fig);println("Saved visualization PNG: $png")
    catch e
        @warn "PNG export failed; viewer is still available" exception=(e,catch_backtrace())
    end
    fig
end

function run()
    println("\n=== PHASE A3: JOINT SAGITTAL/TRANSVERSE Cz CROSSING ===")
    stl=joinpath(ROOT,"head_model","realistic_head.stl")
    reg=joinpath(ROOT,"registration_scalp_refined.toml")
    fidfile=joinpath(ROOT,"target_landmarks.csv")
    reference_only=!isfile(fidfile)
    fid=reference_only ? reference_fif(joinpath(ROOT,"bem","fsaverage-fiducials.fif")) : target_csv(fidfile)
    println("Landmark source: ",reference_only ? "FSAVERAGE REFERENCE ONLY (unverified)" : "TARGET LANDMARK CSV (verify independently)")
    P,F=cluster_stl(FileIO.load(stl),affine(reg);voxel=2.5)
    working=working_component(P,F)
    crown=working[argmax(P[3,working])]
    ini=haskey(fid,"INI") ? fid["INI"] : posterior_proxy(P,fid)
    ini===nothing && error("INI proxy unavailable; supply target_landmarks.csv")
    landmarks=Dict{String,Vector{Float64}}(key=>copy(val) for (key,val) in fid)
    landmarks["INI"]=ini
    println("Inion: ",haskey(fid,"INI") ? "supplied target coordinate" : "UNVERIFIED posterior geometric proxy")
    G=surface_graph(P,F;min_z=-95.0,maxedge=11.0)
    comp=component_from(G,crown)
    println("Crown-connected full-head component: $(length(comp)) / $(size(P,2)) vertices")
    tree=KDTree(P[:,comp]);snap=Dict{String,NamedTuple}()
    for name in ("NAS","INI","LPA","RPA")
        j,gap=nn(tree,landmarks[name]);id=comp[j]
        snap[name]=(id=id,p=P[:,id],gap=gap)
        @printf("  %-4s snap gap %.2f mm\n",name,gap)
    end
    xplane=(landmarks["LPA"][1]+landmarks["RPA"][1])/2
    yplane=P[2,crown]
    roots=Dict(k=>snap[k].id for k in keys(snap))
    prevs=Dict{String,Vector{Int}}()
    distances=Dict{String,Vector{Float64}}()
    specs=(("NAS",1,xplane,25.0,12.0),("INI",1,xplane,25.0,12.0),
           ("LPA",2,yplane,40.0,5.0),("RPA",2,yplane,40.0,5.0))
    for (name,axis,plane,width,lambda) in specs
        dist,prev=dijkstra_map(G,P,roots[name];axis=axis,plane=plane,width=width,lambda=lambda)
        distances[name]=dist;prevs[name]=prev
    end
    baseline=paths_for(P,prevs,roots,crown)
    baseline===nothing && error("Crown is not reachable from each landmark")
    @printf("Old crown: sagittal %.1f mm (via %.1f%%); transverse %.1f mm (via %.1f%%)\n",
        baseline.slen,100*baseline.sfrac,baseline.tlen,100*baseline.tfrac)
    # Only consider plausible TOP-of-head crossing points near old crown.
    # We do not optimize against electrode template or saved EEG labels.
    possible=[i for i in working if norm(P[:,i]-P[:,crown])<=38.0 &&
              P[3,i]>=P[3,crown]-23.0 && abs(P[1,i]-xplane)<=23.0 &&
              all(isfinite(distances[k][i]) for k in ("NAS","INI","LPA","RPA"))]
    crown in possible || push!(possible,crown)
    isempty(possible) && error("No plausible candidate crossings")
    # Shortlist using penalized-distance ratios, then SCORE PHYSICAL path ratios.
    approxscore(i)=begin
        a=distances["NAS"][i];b=distances["INI"][i]
        c=distances["LPA"][i];d=distances["RPA"][i]
        (((a/(a+b)-.5)/.08)^2+((c/(c+d)-.5)/.08)^2+
         .20*(norm(P[:,i]-P[:,crown])/30)^2)
    end
    ordered=sort(possible;by=approxscore)
    shortlist=ordered[1:min(length(ordered),240)]
    crown in shortlist || push!(shortlist,crown)
    results=NamedTuple[]
    bestid=crown;best=baseline;bestscore=Inf
    for i in shortlist
        p=paths_for(P,prevs,roots,i)
        p===nothing && continue
        # Avoid excessive detours, which could fake a 50% crossing point.
        if p.slen>baseline.slen*1.12 || p.tlen>baseline.tlen*1.12
            continue
        end
        sagittal_imbalance=abs(p.sfrac-.5)*100
        transverse_imbalance=abs(p.tfrac-.5)*100
        spatial_shift=norm(P[:,i]-P[:,crown])
        score=((p.sfrac-.5)/.08)^2+((p.tfrac-.5)/.08)^2+
              0.15*(spatial_shift/30)^2
        push!(results,(id=i,score=score,sg_percent=sagittal_imbalance,
            tr_percent=transverse_imbalance,shift=spatial_shift,
            sagittal_length=p.slen,transverse_length=p.tlen))
        if score<bestscore
            bestscore=score;bestid=i;best=p
        end
    end
    isempty(results) && error("No feasible candidate; inspect graph and search radius")
    @printf("Evaluated %d candidates (%d plausible). New crossing shift %.2f mm from crown\n",
        length(results),length(possible),norm(P[:,bestid]-P[:,crown]))
    @printf("Joint candidate: sagittal %.1f mm (via %.1f%%); transverse %.1f mm (via %.1f%%)\n",
        best.slen,100*best.sfrac,best.tlen,100*best.tfrac)
    @printf("Midpoint mismatch: sagittal %.2f -> %.2f mm; transverse %.2f -> %.2f mm\n",
        abs(baseline.sl-baseline.sr)/2,abs(best.sl-best.sr)/2,
        abs(baseline.tl-baseline.tr)/2,abs(best.tl-best.tr)/2)
    if !(abs(best.sfrac-.5)<abs(baseline.sfrac-.5) && abs(best.tfrac-.5)<abs(baseline.tfrac-.5))
        println("NOTE: Joint optimization trades one arc's balance against the other; inspect both before accepting.")
    end
    candfile=joinpath(ROOT,"phaseA3_joint_cz_candidates.csv")
    open(candfile,"w") do io
        println(io,"vertex_id,x_mm,y_mm,z_mm,objective_score,sagittal_half_imbalance_percent,transverse_half_imbalance_percent,shift_from_crown_mm,sagittal_length_mm,transverse_length_mm,selected")
        for r in results
            @printf(io,"%d,%.5f,%.5f,%.5f,%.6f,%.4f,%.4f,%.4f,%.4f,%.4f,%s\n",
                r.id,P[:,r.id]...,r.score,r.sg_percent,r.tr_percent,r.shift,
                r.sagittal_length,r.transverse_length,r.id==bestid ? "true" : "false")
        end
    end
    println("Saved: $candfile")
    pathfile=joinpath(ROOT,"phaseA3_joint_cz_paths.csv")
    open(pathfile,"w") do io
        println(io,"version,arc,point_index,x_mm,y_mm,z_mm")
        for (version,obj) in (("baseline",baseline),("joint_candidate",best))
            for (name,ids) in (("sagittal",obj.sag),("transverse",obj.trans))
                for (j,id) in enumerate(ids)
                    @printf(io,"%s,%s,%d,%.5f,%.5f,%.5f\n",version,name,j,P[:,id]...)
                end
            end
        end
    end
    println("Saved: $pathfile")
    println("SCIENTIFIC LIMITATION: target NAS/LPA/RPA may be unverified; INI is likely a proxy.")
    println("This finds a SELF-CONSISTENT Cz candidate, NOT a measured 10-20 Cz or independent anatomical validation.")
    println("No existing electrode CSV is read or overwritten.")
    view_phaseA3(P,F,landmarks,snap,baseline,best,crown,bestid)
end
run()
end
