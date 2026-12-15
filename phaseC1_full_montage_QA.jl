module PhaseC1FullMontageQA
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


const PAIRS = [("FP1","FP2"),("F3","F4"),("F7","F8"),
    ("FC3","FC4"),("C3","C4"),("C5","C6"),
    ("P3","P4"),("P7","P8"),("O1","O2"),
    ("PO3","PO4"),("PO7","PO8")]

function run()
    println("\n=== PHASE C1: COMPLETE 28-CHANNEL GEOMETRY AUDIT ===")
    file=joinpath(ROOT,"phaseB7_all28_candidates.csv")
    sites=read_positions(file)
    target=target_labels()
    missing=sort(collect(setdiff(target,Set(Base.keys(sites)))))
    extra=sort(collect(setdiff(Set(Base.keys(sites)),target)))
    @printf("Input rows: %d | target coverage: %d / %d | auxiliary: %s\n",
        length(sites),length(intersect(target,Set(Base.keys(sites)))),length(target),
        isempty(extra) ? "none" : join(extra,", "))
    isempty(missing) || error("Missing target channels: $(join(missing, ", "))")
    length(target)==28 || error("Expected 28 montage labels; found $(length(target))")
    labels=sort(collect(target))
    baseline=optional_old() # evaluation only

    # Compare ALL target pairs; never include auxiliary Fpz in montage spacing.
    neigh=Dict{String,Tuple{String,Float64}}()
    closepairs=Tuple{String,String,Float64}[]
    for a in labels
        candidates=[(b,norm(sites[a]-sites[b])) for b in labels if b!=a]
        b,d=sort(candidates,by=last)[1]
        neigh[a]=(b,d)
    end
    for i in 1:(length(labels)-1),j in (i+1):length(labels)
        a,b=labels[i],labels[j];d=norm(sites[a]-sites[b])
        if d<23.0;push!(closepairs,(a,b,d));end
    end
    println("\nPairwise spacing under exploratory 23 mm threshold: $(length(closepairs))")
    for (a,b,d) in sort(closepairs,by=last)
        @printf("  %-4s %-4s  %6.2f mm\n",a,b,d)
    end

    # Check left and right mirroring WITHOUT assuming that matched z/y must equal.
    println("\nLeft/right pair checks (reflect left about x=0, compare to right):")
    symrows=NamedTuple[]
    for (a,b) in PAIRS
        (haskey(sites,a)&&haskey(sites,b)) || continue
        l,r=sites[a],sites[b]
        symmetry=norm([-l[1],l[2],l[3]]-r)
        ap=abs(l[2]-r[2]);height=abs(l[3]-r[3]);lat=abs(abs(l[1])-abs(r[1]))
        push!(symrows,(a=a,b=b,sym=symmetry,ap=ap,z=height,lat=lat))
        @printf("  %-3s/%-3s mirror %.2f mm | AP %.2f mm | height %.2f mm | lateral extent %.2f mm\n",
            a,b,symmetry,ap,height,lat)
    end

    # Use registered realistic STL, but distance is to connected working vertices.
    P,F=registered_mesh()
    G=surface_graph(P,F)
    valid=[i for i in axes(P,2) if P[3,i]>-25 && !isempty(G[i])]
    tree0=KDTree(P[:,valid])
    cz_nearest_index, _ = nn(tree0, sites["CZ"])
    comp = component(G, valid[cz_nearest_index])
    scalp=KDTree(P[:,comp])
    @printf("\nConnected working-scalp vertices: %d / %d\n",length(comp),size(P,2))
    rows=NamedTuple[]
    for lab in labels
        p=sites[lab]
        i,gap=nn(scalp,p)
        ref=haskey(baseline,lab) ? norm(p-baseline[lab]) : NaN
        partner,d=neigh[lab]
        # Note x=0 for midline; other names conventionally odd left, even right.
        lastchar=last(lab)
        signed_ok = if lastchar in ('1','3','5','7')
            p[1]<0
        elseif lastchar in ('2','4','6','8')
            p[1]>0
        else
            true
        end
        flags=String[]
        gap>4.0 && push!(flags,"working_vertex_gap_gt4")
        d<23.0 && push!(flags,"close_neighbor_lt23")
        !signed_ok && push!(flags,"left_right_sign")
        isfinite(ref) && ref>20.0 && push!(flags,"stage19_difference_gt20")
        push!(rows,(label=lab,p=p,gap=gap,ref=ref,neighbor=partner,
            spacing=d,signed_ok=signed_ok,flags=flags))
    end
    dists=[r.gap for r in rows]
    @printf("Nearest working-scalp vertex gap median/max: %.2f / %.2f mm\n",median(dists),maximum(dists))
    flagged=[r for r in rows if !isempty(r.flags)]
    @printf("Flagged channels: %d / 28 (not a clinical pass/fail)\n",length(flagged))
    for r in flagged
        @printf("  %-4s vertex %.2f mm | Stage19 %s | nearest %-4s %.2f mm | %s\n",
            r.label,r.gap,isfinite(r.ref) ? @sprintf("%.2f mm",r.ref) : "n/a",
            r.neighbor,r.spacing,join(r.flags,";"))
    end

    outfile=joinpath(ROOT,"phaseC1_full_montage_QA.csv")
    open(outfile,"w") do io
        println(io,"label,x_mm,y_mm,z_mm,working_vertex_gap_mm,stage19_difference_mm,nearest_channel,nearest_spacing_mm,left_right_sign_ok,review_flags")
        for r in rows
            @printf(io,"%s,%.6f,%.6f,%.6f,%.6f,%s,%s,%.6f,%s,%s\n",
                r.label,r.p...,r.gap,isfinite(r.ref) ? @sprintf("%.6f",r.ref) : "",
                r.neighbor,r.spacing,string(r.signed_ok),join(r.flags,"|"))
        end
    end
    outfile2=joinpath(ROOT,"phaseC1_pair_symmetry_QA.csv")
    open(outfile2,"w") do io
        println(io,"left_label,right_label,reflected_3d_mismatch_mm,AP_mismatch_mm,height_mismatch_mm,lateral_magnitude_mismatch_mm")
        for r in symrows
            @printf(io,"%s,%s,%.6f,%.6f,%.6f,%.6f\n",r.a,r.b,r.sym,r.ap,r.z,r.lat)
        end
    end
    println("Saved: $outfile")
    println("Saved: $outfile2")
    println("IMPORTANT: This is geometry + baseline-consistency QA, not verified 10-10 anatomy.")
    println("Lateral positions (especially F7/F8/P7/P8/PO7/PO8) need further work.")
    println("Viewer is interactive; no screenshot or PNG is saved.")
    viewer(P,F,rows,baseline)
end

function viewer(P,F,rows,baseline)
    GLMakie.activate!(inline=false)
    fig=Figure(size=(1440,940),backgroundcolor=:white)
    ax=Axis3(fig[1,1],aspect=:data,azimuth=pi/4,elevation=.28,
        title="Phase C1 | 28-channel geometric QA (NOT anatomical validation)")
    geom=GeometryBasics.Mesh([Point3f(P[:,i]...) for i in axes(P,2)],
        [GeometryBasics.TriangleFace{Int32}(f...) for f in F])
    mesh!(ax,geom,color=RGBf(.70,.76,.82),shading=true)
    hidedecorations!(ax);hidespines!(ax)
    flagged=[r for r in rows if !isempty(r.flags)]
    clean=[r for r in rows if isempty(r.flags)]
    scatter!(ax,[Point3f(r.p...) for r in clean],color=:dodgerblue,markersize=20)
    scatter!(ax,[Point3f(r.p...) for r in flagged],color=:orange,
        strokecolor=:black,strokewidth=.6,markersize=27)
    allpoints=[Point3f(r.p...) for r in rows]
    labels=text!(ax,allpoints,text=[r.label for r in rows],fontsize=14,color=:black)
    comparelabs=[r.label for r in rows if haskey(baseline,r.label)]
    base=scatter!(ax,[Point3f(baseline[l]...) for l in comparelabs],
        color=:magenta,marker=:xcross,markersize=19,visible=false)
    # Line segments connect pairs closer than 23 mm, but they are NOT scalp paths.
    tiny=Point3f[]
    for i in 1:(length(rows)-1),j in (i+1):length(rows)
        if norm(rows[i].p-rows[j].p)<23.0
            push!(tiny,Point3f(rows[i].p...));push!(tiny,Point3f(rows[j].p...))
        end
    end
    connections = isempty(tiny) ? nothing : linesegments!(ax,tiny,color=:red,linewidth=4)
    controls=fig[2,1]=GridLayout()
    for (j,(lab,az,el)) in enumerate((("Front",pi/2,.12),("Side",0.,.15),
        ("Back",-pi/2,.12),("Top",pi/2,pi/2-.03),("Three-quarter",pi/4,.28)))
        b=Button(fig,label=lab);controls[1,j]=b
        on(b.clicks) do _
            ax.azimuth[]=az;ax.elevation[]=el
        end
    end
    b=Button(fig,label="Toggle labels");controls[1,6]=b
    on(b.clicks) do _;labels.visible[]=!labels.visible[];end
    b=Button(fig,label="Toggle Stage19");controls[1,7]=b
    on(b.clicks) do _;base.visible[]=!base.visible[];end
    b=Button(fig,label="Toggle close pairs");controls[1,8]=b
    on(b.clicks) do _
        if connections!==nothing;connections.visible[]=!connections.visible[];end
    end
    Label(fig[3,1],"Blue: no exploratory flags | Orange: review | Red lines: <23 mm straight-line spacing | Magenta: Stage19 optional | NO PNG",fontsize=14)
    display(fig)
    ACTIVE_VIEW[]=fig
end
end # module
PhaseC1FullMontageQA.run()
