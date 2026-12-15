module PhaseB2ElevenQA
using FileIO, MeshIO, GeometryBasics, GLMakie
using TOML, DelimitedFiles, Statistics, LinearAlgebra, Printf, NearestNeighbors
const ROOT = @__DIR__
const ACTIVE_VIEW = Ref{Any}(nothing)
const BASE_LABELS = ("FPZ", "FZ", "CZ", "PZ", "OZ", "C3", "C4")
const EXTRA_LABELS = ("F3", "F4", "P3", "P4")
const ALL_LABELS = (BASE_LABELS..., EXTRA_LABELS...)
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

function qa()
    println("\n=== PHASE B2-QA: 11 ELECTRODE GEOMETRY AND SPACING ===")
    csv=joinpath(ROOT,"phaseB2_eleven_sites.csv")
    sites=read_positions(csv)
    all(haskey(sites,k) for k in ALL_LABELS) || error("B2 CSV missing one or more of the 11 required labels")
    length(sites)==11 || @warn "B2 CSV includes $(length(sites)) labels rather than 11"
    P,F=registered_mesh()
    G=surface_graph(P,F)
    above=[i for i in axes(P,2) if P[3,i]>-25 && !isempty(G[i])]
    tree0=KDTree(P[:,above]); refidx,_=nn(tree0,sites["CZ"])
    comp=component(G,above[refidx]); ctree=KDTree(P[:,comp])
    @printf("Working CZ-connected scalp graph: %d / %d simplified vertices\n", length(comp),size(P,2))
    old=optional_old()
    midx=sites["CZ"][1]
    qa_rows=NamedTuple[]
    for lab in ALL_LABELS
        xyz=sites[lab]
        j,gap=nn(ctree,xyz)
        near=P[:,comp[j]]
        others=[(name,norm(xyz-sites[name])) for name in ALL_LABELS if name!=lab]
        nearname,spacing=others[argmin(last.(others))]
        # Left/right orientation is a simple diagnostic, not anatomical accuracy.
        sideok=endswith(lab,"3") ? xyz[1]<midx : endswith(lab,"4") ? xyz[1]>midx : true
        diff=haskey(old,lab) ? norm(xyz-old[lab]) : NaN
        flags=String[]
        gap>4.0 && push!(flags,"FAR_FROM_CZ_COMPONENT")
        spacing<20.0 && push!(flags,"CLOSE_TO_$(nearname)")
        !sideok && push!(flags,"SIDE_ORDER")
        isfinite(diff)&&diff>15.0 && push!(flags,"LARGE_PRIOR_DELTA")
        push!(qa_rows,(label=lab,p=xyz,gap=gap,near=near,nearest=nearname,spacing=spacing,
             sideok=sideok,diff=diff,flags=flags))
    end
    pairs=(("C3","C4"),("F3","F4"),("P3","P4"))
    @printf("Minimum pairwise spacing: %.2f mm\n",minimum(r.spacing for r in qa_rows))
    for (l,r) in pairs
        a,b=sites[l],sites[r]
        @printf("%-2s / %-2s: straight-line spacing %6.2f mm | anterior-posterior difference %.2f mm | height difference %.2f mm\n",
                 l,r,norm(a-b),abs(a[2]-b[2]),abs(a[3]-b[3]))
    end
    println("Proximity is measured to closest CZ-connected working VERTEX, not exact STL triangles.")
    @printf("Median / max working-vertex distance: %.2f / %.2f mm\n",median([r.gap for r in qa_rows]), maximum(r.gap for r in qa_rows))
    flagged=count(r->!isempty(r.flags),qa_rows)
    @printf("Diagnostic flags: %d / 11 (thresholds are exploratory)\n",flagged)
    for r in qa_rows
        @printf("  %-3s | vertex gap %5.2f | closest %-3s %5.2f | prior difference %s | %s\n",
            r.label,r.gap,r.nearest,r.spacing,isfinite(r.diff) ? @sprintf("%.2f",r.diff) : "n/a",
            isempty(r.flags) ? "no flags" : join(r.flags,";"))
    end
    out=joinpath(ROOT,"phaseB2_eleven_site_QA.csv")
    open(out,"w") do io
        println(io,"label,x_mm,y_mm,z_mm,cz_component_vertex_gap_mm,closest_electrode,closest_spacing_mm,stage19_difference_mm,side_check,flags")
        for r in qa_rows
            @printf(io,"%s,%.5f,%.5f,%.5f,%.5f,%s,%.5f,%s,%s,%s\n",
              r.label,r.p...,r.gap,r.nearest,r.spacing,isfinite(r.diff) ? @sprintf("%.5f",r.diff) : "",
              r.sideok ? "PASS" : "FAIL", isempty(r.flags) ? "none" : join(r.flags,";"))
        end
    end
    println("Saved: $out")
    make_view(P,F,qa_rows,sites)
end
function make_view(P,F,rows,sites)
    GLMakie.activate!(inline=false)
    fig=Figure(size=(1440,920),backgroundcolor=:white)
    ax=Axis3(fig[1,1],aspect=:data,azimuth=pi/4,elevation=.28,
        title="Phase B2-QA | 11 scalp sites (geometry only; anatomy UNVERIFIED)")
    geom=GeometryBasics.Mesh([Point3f(P[:,i]...) for i in axes(P,2)],
        [GeometryBasics.TriangleFace{Int32}(f...) for f in F])
    mesh!(ax,geom,color=RGBf(.70,.76,.82),shading=true)
    hidedecorations!(ax);hidespines!(ax)
    pts=[Point3f(r.p...) for r in rows]
    cols=[!isempty(r.flags) ? :red : r.label in EXTRA_LABELS ? :orange : :dodgerblue for r in rows]
    scatter!(ax,pts,color=cols,markersize=25,strokecolor=:black,strokewidth=.6)
    labels=text!(ax,pts,text=[r.label for r in rows],fontsize=18,color=:black)
    conn=Any[]
    for (l,r) in (("C3","C4"),("F3","F4"),("P3","P4"))
        push!(conn,lines!(ax,[Point3f(sites[l]...),Point3f(sites[r]...)],color=(:yellow,.7),linewidth=3))
    end
    links=Any[]
    for row in rows
        if row.gap>1.0
            push!(links,lines!(ax,[Point3f(row.p...),Point3f(row.near...)],color=:magenta,linewidth=3))
        end
    end
    ctrl=fig[2,1]=GridLayout()
    views=(("Front",pi/2,.12),("Side",0.,.15),("Back",-pi/2,.12),
           ("Top",pi/2,pi/2-.03),("Three-quarter",pi/4,.28))
    for (j,(name,az,el)) in enumerate(views)
        b=Button(fig,label=name);ctrl[1,j]=b
        on(b.clicks) do _
            ax.azimuth[]=az;ax.elevation[]=el
        end
    end
    b=Button(fig,label="Toggle labels");ctrl[1,6]=b
    on(b.clicks) do _; labels.visible[]=!labels.visible[]; end
    b=Button(fig,label="Toggle pair lines");ctrl[1,7]=b
    on(b.clicks) do _; for p in conn;p.visible[]=!p.visible[];end;end
    b=Button(fig,label="Toggle gaps");ctrl[1,8]=b
    on(b.clicks) do _; for p in links;p.visible[]=!p.visible[];end;end
    png=joinpath(ROOT,"phaseB2_eleven_site_QA.png")
    b=Button(fig,label="Save PNG");ctrl[1,9]=b
    on(b.clicks) do _; save(png,fig);println("Saved: $png");end
    Label(fig[3,1],"Blue: 7 B1 sites | Orange: 4 B2 sites | Red: diagnostic flags | Yellow: pair connections | Magenta: surface gaps | NO anatomical ground truth",fontsize=14)
    display(fig);ACTIVE_VIEW[]=fig
    try
        save(png,fig);println("Saved screenshot: $png")
    catch e
        @warn "Could not save screenshot" exception=(e,catch_backtrace())
    end
end
qa()
end # module
