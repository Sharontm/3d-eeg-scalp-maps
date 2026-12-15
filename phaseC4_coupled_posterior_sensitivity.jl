module PhaseC4CoupledPosteriorSensitivity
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

# Original B4 uses 0.70; test surrounding predetermined fractions.
# These comparisons are hypotheses only. Neither Stage19 nor B7 channel
# coordinates influence the B4 endpoint estimation.
const FRACTIONS = (0.70, 0.80, 0.90)
const TARGETS = (("F7","F3",-1),("F8","F4",1),
                 ("P7","P3",-1),("P8","P4",1))

function select_endpoint(P,comp,anchor,side,lab)
    x0,y0,z0=anchor
    tx=x0+side*29.0
    tz=z0-39.0
    available=Int[]
    for i in comp
        x,y,z=P[:,i]
        if side*(x-x0)>8 && abs(y-y0)<26 && z<z0-12 && z>-23
            push!(available,i)
        end
    end
    isempty(available) && error("$lab no viable geometric endpoint; check head axes and mesh")
    score(i)=begin
        x,y,z=P[:,i]
        ((x-tx)/28)^2+((y-y0)/14)^2+((z-tz)/25)^2
    end
    available[argmin(score.(available))]
end

function pair_distance(a,b)
    norm(a-b)
end


const PO_FRACTIONS=(0.20,0.30,0.40,0.50)
const SUBJECTS=("P7","P8","PO7","PO8")

function run()
    println("\n=== PHASE C4: COUPLED POSTERIOR P7/P8 + PO7/PO8 SENSITIVITY ===")
    final=read_positions(joinpath(ROOT,"phaseB7_all28_candidates.csv"))
    anchors=read_positions(joinpath(ROOT,"phaseB3_intermediate_sites.csv"))
    reference=optional_old()  # strictly a post-hoc comparison
    required=("CZ","P3","P4","P7","P8","O1","O2","PO3","PO4","PO7","PO8")
    all(haskey(final,k) for k in required) || error("B7 file is missing required posterior labels")
    P,F=registered_mesh();G=surface_graph(P,F)
    active=[i for i in axes(P,2) if P[3,i]>-25 && !isempty(G[i])]
    seed_tree=KDTree(P[:,active]);seed_local,_=nn(seed_tree,anchors["CZ"])
    comp=component(G,active[seed_local]);tree=KDTree(P[:,comp])
    snap(q)=begin j,g=nn(tree,q);(comp[j],g) end
    @printf("Connected scalp: %d / %d working vertices\n",length(comp),size(P,2))

    parent=Dict{String,Dict{Float64,Vector{Float64}}}()
    for (lab,anchor_lab,sgn) in (("P7","P3",-1),("P8","P4",1))
        start,g=snap(anchors[anchor_lab]);g<5 || error("Anchor $anchor_lab gap $g mm")
        finish=select_endpoint(P,comp,anchors[anchor_lab],sgn,lab)
        ids=route(G,P,start,finish;target_y=anchors[anchor_lab][2],width=16.,lambda=5.)
        parent[lab]=Dict(f=>first(along(P,ids,f)) for f in FRACTIONS)
        @printf("  %-3s baseline reproduction f=0.70 vs B7: %.3f mm\n",lab,norm(parent[lab][0.70]-final[lab]))
    end
    # IMPORTANT: downstream posterior candidates are re-routed from the *new* P7/P8
    # coordinates to the unchanged O1/O2. PO3/PO4 remain fixed comparators.
    candidates=Dict{Tuple{Float64,Float64},Dict{String,Vector{Float64}}}()
    rows=NamedTuple[]
    for fp in FRACTIONS, fpo in PO_FRACTIONS
        d=Dict{String,Vector{Float64}}(k=>copy(v) for (k,v) in final)
        d["P7"]=parent["P7"][fp];d["P8"]=parent["P8"][fp]
        lens=Float64[]
        for (po,par,occ) in (("PO7","P7","O1"),("PO8","P8","O2"))
            a,ga=snap(d[par]);b,gb=snap(d[occ]);max(ga,gb)<5 || error("Anchor gap >5 mm for $po")
            ids=shortest_surface_path(G,a,b)
            q,L=along(P,ids,fpo)
            d[po]=q;push!(lens,L)
        end
        # All pairwise distances across 28 actual channels; helper FPZ excluded.
        names=sort([k for k in keys(d) if k!="FPZ"])
        closest=(Inf,"","")
        for i in 1:(length(names)-1), j in (i+1):length(names)
            a,b=names[i],names[j];r=norm(d[a]-d[b])
            if r<closest[1];closest=(r,a,b);end
        end
        pp7=norm(d["P7"]-d["PO7"]);pp8=norm(d["P8"]-d["PO8"])
        pp37=norm(d["PO3"]-d["PO7"]);pp48=norm(d["PO4"]-d["PO8"])
        mirrorpar=norm([-d["P7"][1],d["P7"][2],d["P7"][3]]-d["P8"])
        mirrorpo=norm([-d["PO7"][1],d["PO7"][2],d["PO7"][3]]-d["PO8"])
        # Stage19 is compared separately; it never chooses a candidate.
        compare(k)=haskey(reference,k) ? norm(d[k]-reference[k]) : NaN
        refp=(compare("P7"),compare("P8"),compare("PO7"),compare("PO8"))
        shift=(norm(d[k]-final[k]) for k in SUBJECTS)
        shifts=Tuple(shift)
        push!(rows,(fp=fp,fpo=fpo,gap=closest[1],pair1=closest[2],pair2=closest[3],
            pp7=pp7,pp8=pp8,pp37=pp37,pp48=pp48,mirrorpar=mirrorpar,mirrorpo=mirrorpo,
            lengths=Tuple(lens),refp=refp,shifts=shifts))
        candidates[(fp,fpo)]=d
    end
    println("\nP fraction | PO fraction | P7-PO7 / P8-PO8 | PO3-PO7 / PO4-PO8 | min gap (pair) | P mirror / PO mirror")
    for r in rows
        @printf("   %.2f     |    %.2f     | %5.1f / %5.1f     | %5.1f / %5.1f       | %5.1f (%s-%s) | %4.1f / %4.1f\n",
            r.fp,r.fpo,r.pp7,r.pp8,r.pp37,r.pp48,r.gap,r.pair1,r.pair2,r.mirrorpar,r.mirrorpo)
    end
    out=joinpath(ROOT,"phaseC4_coupled_posterior_sensitivity.csv")
    open(out,"w") do io
        println(io,"P_fraction,PO_fraction,minimum_spacing_mm,closest_label_A,closest_label_B,P7_PO7_mm,P8_PO8_mm,PO3_PO7_mm,PO4_PO8_mm,P_mirror_mm,PO_mirror_mm,PO7_route_mm,PO8_route_mm,P7_Stage19_mm,P8_Stage19_mm,PO7_Stage19_mm,PO8_Stage19_mm,P7_shift_B7_mm,P8_shift_B7_mm,PO7_shift_B7_mm,PO8_shift_B7_mm,P7_x_mm,P7_y_mm,P7_z_mm,P8_x_mm,P8_y_mm,P8_z_mm,PO7_x_mm,PO7_y_mm,PO7_z_mm,PO8_x_mm,PO8_y_mm,PO8_z_mm")
        for r in rows
            d=candidates[(r.fp,r.fpo)]
            nums=(r.fp,r.fpo,r.gap,r.pair1,r.pair2,r.pp7,r.pp8,r.pp37,r.pp48,r.mirrorpar,r.mirrorpo,
                r.lengths...,r.refp...,r.shifts...,d["P7"]...,d["P8"]...,d["PO7"]...,d["PO8"]...)
            println(io,join([x isa String ? x : isfinite(x) ? @sprintf("%.6f",x) : "" for x in nums],","))
        end
    end
    println("\nSaved: $out")
    println("Original settings: P fraction 0.70; PO fraction 0.30.")
    println("Parent and child electrode candidates are updated together; other channels remain fixed.")
    println("This is geometric sensitivity, not clinical or landmark validation. No candidate is automatically accepted.")
    viewer(P,F,final,candidates,reference)
end

function viewer(P,F,final,candidates,reference)
    GLMakie.activate!(inline=false)
    fig=Figure(size=(1460,940),backgroundcolor=:white)
    ax=Axis3(fig[1,1],aspect=:data,azimuth=pi/4,elevation=.28,
        title="Phase C4 | coupled posterior sensitivity (unverified)")
    geom=GeometryBasics.Mesh([Point3f(P[:,i]...) for i in axes(P,2)],
        [GeometryBasics.TriangleFace{Int32}(t...) for t in F])
    mesh!(ax,geom,color=RGBf(.72,.77,.82),shading=true)
    hidedecorations!(ax);hidespines!(ax)
    unchanged=[k for k in keys(final) if k!="FPZ" && !(k in SUBJECTS)]
    scatter!(ax,[Point3f(final[k]...) for k in unchanged],color=:dodgerblue,markersize=17)
    scatter!(ax,[Point3f(final[k]...) for k in SUBJECTS],color=:orange,markersize=22)
    keys_grid=[(a,b) for a in FRACTIONS for b in PO_FRACTIONS]
    initial=findfirst(==((0.70,0.30)),keys_grid)
    current=Ref(something(initial,1))
    sites=Observable([Point3f(candidates[keys_grid[current[]]][k]...) for k in SUBJECTS])
    scatter!(ax,sites,color=:limegreen,markersize=27,strokecolor=:black,strokewidth=1)
    labelplot=text!(ax,sites,text=collect(SUBJECTS),fontsize=16,color=:black)
    refnames=[k for k in SUBJECTS if haskey(reference,k)]
    priorplot=scatter!(ax,[Point3f(reference[k]...) for k in refnames],
        color=:magenta,marker=:xcross,markersize=19,visible=false)
    control=fig[2,1]=GridLayout()
    for (j,(name,az,el)) in enumerate((("Front",pi/2,.12),("Side",0.,.15),
        ("Back",-pi/2,.12),("Top",pi/2,pi/2-.03),("Three-quarter",pi/4,.28)))
        b=Button(fig,label=name);control[1,j]=b
        on(b.clicks) do _;ax.azimuth[]=az;ax.elevation[]=el;end
    end
    b=Button(fig,label="Next coupled candidate (12 combinations)")
    control[1,6]=b
    on(b.clicks) do _
        current[]=mod1(current[]+1,length(keys_grid))
        key=keys_grid[current[]];d=candidates[key]
        sites[]=[Point3f(d[k]...) for k in SUBJECTS]
        @printf("Viewing P fraction %.2f, PO fraction %.2f\n",key[1],key[2])
    end
    b=Button(fig,label="Toggle Stage19");control[1,7]=b
    on(b.clicks) do _;priorplot.visible[]=!priorplot.visible[];end
    b=Button(fig,label="Toggle labels");control[1,8]=b
    on(b.clicks) do _;labelplot.visible[]=!labelplot.visible[];end
    Label(fig[3,1],"Blue: unchanged | Orange: original B7 | Green: P7/P8 and PO7/PO8 recomputed together | Magenta: reference",fontsize=14)
    display(fig)
    ACTIVE_VIEW[]=fig
end
end # module
PhaseC4CoupledPosteriorSensitivity.run()
