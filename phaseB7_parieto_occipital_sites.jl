module PhaseB7ParietoOccipital
using FileIO, MeshIO, GeometryBasics, GLMakie
using TOML, DelimitedFiles, Statistics, LinearAlgebra, Printf, NearestNeighbors
const ROOT = @__DIR__
const ACTIVE_VIEW = Ref{Any}(nothing)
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
function target_labels()
    v,h=read_csv(joinpath(ROOT,"bem","electrodes_mapped.csv"))
    col=get(h,"label",1)
    Set(uppercase(strip(string(v[i,col]))) for i in axes(v,1))
end

function shortest_surface_path(G,src,dst)
    dist=fill(Inf,length(G));prev=zeros(Int,length(G));dist[src]=0.0
    heap=Tuple{Float64,Int}[(0.0,src)]
    while !isempty(heap)
        du,u=heap_pop!(heap)
        du>dist[u]+1e-10 && continue
        u==dst && break
        for (v,w) in G[u]
            cand=du+w
            if cand<dist[v]
                dist[v]=cand;prev[v]=u;heap_push!(heap,(cand,v))
            end
        end
    end
    isfinite(dist[dst]) || error("No connected route between requested scalp anchors")
    ids=Int[];q=dst
    for _ in 1:(length(G)+1)
        push!(ids,q)
        q==src && break
        q=prev[q]
        q==0 && error("Broken path predecessor chain")
    end
    reverse!(ids)
    ids
end

# Existing anchor A -> existing anchor B, fixed fraction along the surface path.
# FP candidates: halfway between frontal midline and lateral anterior anchors.
# Occipital candidates: 35% from Oz toward lateral parietal sites.
# These fractions are exploratory and must NOT be interpreted as official 10-10 rules.

# Route fractions are prespecified exploratory hypotheses.
# Neither prior montage coordinates nor clinical electrode measurements choose them.
const TARGETS = [
    ("PO3", "P3", "O1", 0.55),
    ("PO4", "P4", "O2", 0.55),
    ("PO7", "P7", "O1", 0.30),
    ("PO8", "P8", "O2", 0.30),
]

function run()
    println("\n=== PHASE B7: PO3/PO4/PO7/PO8 REALISTIC-STL PATH CANDIDATES ===")
    prior=read_positions(joinpath(ROOT,"phaseB6_frontopolar_occipital_sites.csv"))
    labels=target_labels()
    missing=sort(collect(setdiff(labels,Set(Base.keys(prior)))))
    println("Input positions: $(length(prior)), including possible helper FPZ")
    println("Target-montage channels: $(length(labels))")
    println("Missing target labels: $(join(missing, ", "))")
    targets=[t for t in TARGETS if t[1] in labels && !haskey(prior,t[1])]
    isempty(targets) && error("No outstanding PO3/PO4/PO7/PO8 target positions")
    P,F=registered_mesh()
    G=surface_graph(P,F)
    active=[i for i in axes(P,2) if P[3,i]>-25 && !isempty(G[i])]
    seed_tree=KDTree(P[:,active])
    seedlocal,czgap=nn(seed_tree,prior["CZ"])
    comp=component(G,active[seedlocal]);tree=KDTree(P[:,comp])
    @printf("Connected scalp working component: %d / %d vertices; CZ gap %.2f mm\n",length(comp),size(P,2),czgap)
    snap(p)=begin idx,d=nn(tree,p);(comp[idx],d) end
    reference=optional_old() # evaluation only
    fresh=Dict{String,Vector{Float64}}()
    paths=Dict{String,Vector{Int}}()
    rows=NamedTuple[]
    for (lab,startlab,endlab,fraction) in targets
        haskey(prior,startlab) || error("Missing anchor $startlab")
        haskey(prior,endlab) || error("Missing anchor $endlab")
        a,agap=snap(prior[startlab]);b,bgap=snap(prior[endlab])
        maxgap=max(agap,bgap)
        maxgap<=5 || error("$lab anchor is too far from connected scalp: $(round(maxgap,digits=2)) mm")
        ids=shortest_surface_path(G,a,b)
        q,L=along(P,ids,fraction)
        _,gap=nn(tree,q)
        comp_delta=haskey(reference,lab) ? norm(q-reference[lab]) : NaN
        expected_side=endswith(lab,"3")||endswith(lab,"7") ? -1. : 1.
        side_ok=expected_side*q[1]>5
        # All existing points, excluding Fpz auxiliary only for reported spacing.
        neighbors=Dict(k=>v for (k,v) in merge(prior,fresh) if k!=lab && k!="FPZ")
        nearest_lab=first(Base.keys(neighbors))
        nearest_dist=Inf
        for (k,v) in neighbors
            d=norm(q-v)
            if d<nearest_dist;nearest_dist=d;nearest_lab=k;end
        end
        warning=!side_ok || gap>4.0 || L>180.0 || nearest_dist<23.0 ||
            (isfinite(comp_delta) && comp_delta>20.0)
        fresh[lab]=q
        paths[lab]=ids
        push!(rows,(label=lab,start=startlab,finish=endlab,fraction=fraction,
          xyz=q,path_length=L,anchor_gap=maxgap,surface_gap=gap,
          delta=comp_delta,nearest_label=nearest_lab,nearest_dist=nearest_dist,
          side_ok=side_ok,review=warning))
        @printf("%-3s %s -> %-2s | XYZ (%7.2f, %7.2f, %7.2f) mm | path %6.2f mm | fraction %.2f | anchor gap %.2f mm | Stage19 %s | nearest %s %.2f mm | %s\n",
            lab,startlab,endlab,q...,L,fraction,maxgap,
            isfinite(comp_delta) ? @sprintf("%.2f mm",comp_delta) : "n/a",
            nearest_lab,nearest_dist,warning ? "REVIEW" : "geometric checks OK")
    end
    all_sites=merge(copy(prior),fresh)
    # Re-check minimum spacing among all 28 target positions after adding the final four.
    full=sort(collect(intersect(labels,Set(Base.keys(all_sites)))))
    closepairs=Tuple{String,String,Float64}[]
    for i in 1:(length(full)-1),j in (i+1):length(full)
        d=norm(all_sites[full[i]]-all_sites[full[j]])
        d<23.0 && push!(closepairs,(full[i],full[j],d))
    end
    out=joinpath(ROOT,"phaseB7_all28_candidates.csv")
    open(out,"w") do io
        println(io,"label,x_mm,y_mm,z_mm,source,target_channel")
        for lab in sort(collect(Base.keys(all_sites)))
            p=all_sites[lab]
            source=haskey(fresh,lab) ? "B7_experimental_surface_route" : "B6_or_earlier"
            @printf(io,"%s,%.6f,%.6f,%.6f,%s,%s\n",lab,p...,source,string(lab in labels))
        end
    end
    diag=joinpath(ROOT,"phaseB7_parieto_occipital_diagnostics.csv")
    open(diag,"w") do io
        println(io,"label,anchor_start,anchor_end,route_fraction,path_length_mm,max_anchor_gap_mm,working_vertex_gap_mm,stage19_difference_mm,nearest_existing_label,nearest_existing_distance_mm,side_ok,needs_review")
        for r in rows
            @printf(io,"%s,%s,%s,%.3f,%.6f,%.6f,%.6f,%s,%s,%.6f,%s,%s\n",
                r.label,r.start,r.finish,r.fraction,r.path_length,r.anchor_gap,r.surface_gap,
                isfinite(r.delta) ? @sprintf("%.6f",r.delta) : "",r.nearest_label,
                r.nearest_dist,string(r.side_ok),string(r.review))
        end
    end
    after=sort(collect(setdiff(labels,Set(Base.keys(all_sites)))))
    @printf("Target coverage: %d / %d\n",length(full),length(labels))
    println("Remaining target labels: $(isempty(after) ? "none" : join(after, ", "))")
    println("Target-channel spacing under 23 mm: $(length(closepairs)) pairs")
    for (a,b,d) in closepairs
        @printf("  CHECK CLOSE PAIR: %s -- %s : %.2f mm\n",a,b,d)
    end
    println("Saved: $out")
    println("Saved: $diag")
    println("WARNING: Coverage is NOT anatomical accuracy. Previous F7/F8/P7/P8 anchoring remains unresolved.")
    println("PO placement fractions are experimental, not official 10-10 rules.")
    println("No screenshot will be saved.")
    viewer(P,F,prior,fresh,paths,reference,rows)
end

function viewer(P,F,prior,fresh,paths,reference,rows)
    GLMakie.activate!(inline=false)
    fig=Figure(size=(1460,940),backgroundcolor=:white)
    ax=Axis3(fig[1,1],aspect=:data,azimuth=pi/4,elevation=.28,
        title="Phase B7 | Four PO candidates on REALISTIC STL (UNVERIFIED)")
    geom=GeometryBasics.Mesh([Point3f(P[:,i]...) for i in axes(P,2)],
        [GeometryBasics.TriangleFace{Int32}(f...) for f in F])
    mesh!(ax,geom,color=RGBf(.70,.76,.82),shading=true)
    hidedecorations!(ax);hidespines!(ax)
    old_labels=sort(collect(Base.keys(prior)))
    new_labels=sort(collect(Base.keys(fresh)))
    blue=[Point3f(prior[k]...) for k in old_labels]
    orange=[Point3f(fresh[k]...) for k in new_labels]
    scatter!(ax,blue,color=:dodgerblue,markersize=16)
    scatter!(ax,orange,color=:orange,markersize=28,strokecolor=:black,strokewidth=.7)
    labels_plot=text!(ax,vcat(blue,orange),text=vcat(old_labels,new_labels),fontsize=14,color=:black)
    lines_on=Any[]
    for (lab,ids) in sort(collect(paths),by=first)
        col=endswith(lab,"3")||endswith(lab,"4") ? :green3 : :purple
        push!(lines_on,lines!(ax,[Point3f(P[:,i]...) for i in ids],color=col,linewidth=4))
    end
    comparable=[lab for lab in new_labels if haskey(reference,lab)]
    compare=scatter!(ax,[Point3f(reference[lab]...) for lab in comparable],
        color=:magenta,marker=:xcross,markersize=22,visible=false)
    ctrl=fig[2,1]=GridLayout()
    for (j,(lab,az,el)) in enumerate((("Front",pi/2,.12),("Side",0.,.15),
        ("Back",-pi/2,.12),("Top",pi/2,pi/2-.03),("Three-quarter",pi/4,.28)))
        btn=Button(fig,label=lab);ctrl[1,j]=btn
        on(btn.clicks) do _
            ax.azimuth[]=az;ax.elevation[]=el
        end
    end
    btn=Button(fig,label="Toggle paths");ctrl[1,6]=btn
    on(btn.clicks) do _
        for p in lines_on;p.visible[]=!p.visible[];end
    end
    btn=Button(fig,label="Toggle labels");ctrl[1,7]=btn
    on(btn.clicks) do _;labels_plot.visible[]=!labels_plot.visible[];end
    btn=Button(fig,label="Toggle Stage19 comparison");ctrl[1,8]=btn
    on(btn.clicks) do _;compare.visible[]=!compare.visible[];end
    Label(fig[3,1],"Blue: 25 prior sites incl. FPZ | Orange: 4 new PO sites | Green: PO3/4 paths | Purple: PO7/8 paths | Anatomical status: UNVERIFIED | NO PNG",fontsize=14)
    display(fig)
    ACTIVE_VIEW[]=fig
end
end # module
PhaseB7ParietoOccipital.run()
