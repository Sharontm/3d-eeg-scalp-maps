module PhaseC3LateralAnchorSensitivity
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
const FRACTIONS = (0.50, 0.60, 0.70, 0.80, 0.90)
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

function run()
    println("\n=== PHASE C3: LATERAL F7/F8/P7/P8 SENSITIVITY (NO OVERWRITES) ===")
    final=read_positions(joinpath(ROOT,"phaseB7_all28_candidates.csv"))
    anchors=read_positions(joinpath(ROOT,"phaseB3_intermediate_sites.csv"))
    reference=optional_old() # evaluation ONLY
    all(haskey(final,n) for n in ("F7","F8","P7","P8","PO7","PO8","F3","F4","P3","P4")) ||
        error("B7 montage missing lateral or neighboring labels")
    P,F=registered_mesh();G=surface_graph(P,F)
    active=[i for i in axes(P,2) if P[3,i]>-25 && !isempty(G[i])]
    seed_tree=KDTree(P[:,active])
    seedi,_=nn(seed_tree,anchors["CZ"])
    comp=component(G,active[seedi]);tree=KDTree(P[:,comp])
    snap(q)=begin j,g=nn(tree,q);(comp[j],g) end
    @printf("Connected scalp: %d / %d simplified vertices\n",length(comp),size(P,2))
    paths=Dict{String,Vector{Int}}()
    choices=Dict{String,Dict{Float64,Vector{Float64}}}()
    for (lab,anchor_lab,sgn) in TARGETS
        av,gap=snap(anchors[anchor_lab])
        gap<5 || error("$lab anchor gap $(round(gap,digits=2)) mm > 5 mm")
        endpoint_vertex=select_endpoint(P,comp,anchors[anchor_lab],sgn,lab)
        ids=route(G,P,av,endpoint_vertex;target_y=anchors[anchor_lab][2],width=16.,lambda=5.)
        paths[lab]=ids
        d=Dict{Float64,Vector{Float64}}()
        for f in FRACTIONS
            p,L=along(P,ids,f)
            d[f]=p
        end
        choices[lab]=d
        _,L=along(P,ids,0.70)
        @printf("  %-3s: %s to geometric endpoint | route %.2f mm | anchor snap %.2f mm\n",lab,anchor_lab,L,gap)
        @printf("       reproduced B4 (f=0.70) vs B7: %.2f mm\n",norm(d[0.70]-final[lab]))
    end
    # The four sites are re-estimated jointly using the same fractional hypothesis.
    # PO7/PO8 are deliberately held fixed; a parent change would require
    # recalculating dependent posterior channels in a later stage.
    println("\nFraction | F7/8 Stage19 mean | P7/8 Stage19 mean | F mirror | P mirror | minimum fixed-neighbor gap | P7-PO7 / P8-PO8")
    report=NamedTuple[]
    fixed=sort([k for k in keys(final) if k != "FPZ" && !(k in ("F7","F8","P7","P8"))])
    for f in FRACTIONS
        a=choices["F7"][f];b=choices["F8"][f]
        c=choices["P7"][f];d=choices["P8"][f]
        vals=[a,b,c,d]
        fmirror=norm([-a[1],a[2],a[3]]-b)
        pmirror=norm([-c[1],c[2],c[3]]-d)
        gap=minimum(norm(q-final[name]) for q in vals for name in fixed)
        # Also test separation among the four changing electrodes.
        for i in 1:4, j in (i+1):4
            gap=min(gap,norm(vals[i]-vals[j]))
        end
        prior(lab)=haskey(reference,lab) ? norm(choices[lab][f]-reference[lab]) : NaN
        fs=[prior("F7"),prior("F8")];ps=[prior("P7"),prior("P8")]
        fmean=all(isfinite,fs) ? mean(fs) : NaN
        pmean=all(isfinite,ps) ? mean(ps) : NaN
        pp7=norm(c-final["PO7"]);pp8=norm(d-final["PO8"])
        # Relative to B7, how far are candidate lateral sites moved?
        shifts=[norm(choices[n][f]-final[n]) for n in ("F7","F8","P7","P8")]
        push!(report,(f=f,fs=fs,ps=ps,fmean=fmean,pmean=pmean,fmirror=fmirror,pmirror=pmirror,
            gap=gap,pp7=pp7,pp8=pp8,shifts=shifts))
        fmt(x)=isfinite(x) ? @sprintf("%5.1f",x) : "  n/a"
        @printf("  %.2f   |  %s              |  %s              | %6.2f   | %6.2f   | %6.2f                     | %5.2f / %5.2f\n",
            f,fmt(fmean),fmt(pmean),fmirror,pmirror,gap,pp7,pp8)
    end
    out=joinpath(ROOT,"phaseC3_lateral_fraction_sensitivity.csv")
    open(out,"w") do io
        println(io,"fraction,F7_stage19_mm,F8_stage19_mm,P7_stage19_mm,P8_stage19_mm,frontal_mirror_gap_mm,parietal_mirror_gap_mm,min_fixed_neighbor_mm,P7_PO7_mm,P8_PO8_mm,F7_shift_B7_mm,F8_shift_B7_mm,P7_shift_B7_mm,P8_shift_B7_mm,F7_x_mm,F7_y_mm,F7_z_mm,F8_x_mm,F8_y_mm,F8_z_mm,P7_x_mm,P7_y_mm,P7_z_mm,P8_x_mm,P8_y_mm,P8_z_mm")
        for row in report
            f=row.f
            numbers=(row.fs...,row.ps...,row.fmirror,row.pmirror,row.gap,row.pp7,row.pp8,row.shifts...,
                choices["F7"][f]...,choices["F8"][f]...,choices["P7"][f]...,choices["P8"][f]...)
            # Keep Stage19 missing measurements blank, don't write NaN as a score.
            println(io,join(vcat([@sprintf("%.2f",f)],
                [isfinite(x) ? @sprintf("%.6f",x) : "" for x in numbers]),","))
        end
    end
    println("\nSaved: $out")
    println("NOTE: PO7/PO8 still use the original B7 P7/P8 anchors; the displayed pair gaps are diagnostic only.")
    println("NOTE: Comparing with Stage19 does not establish anatomy or choose an optimum fraction.")
    println("NOTE: f=0.70 is the B4 original; if reproduced shift is large, investigate implementation drift.")
    println("NO 28-channel montage overwritten; no PNG/screenshot saved.")
    viewer(P,F,final,choices,paths,reference)
end

function viewer(P,F,final,choices,paths,reference)
    GLMakie.activate!(inline=false)
    fig=Figure(size=(1460,940),backgroundcolor=:white)
    ax=Axis3(fig[1,1],aspect=:data,azimuth=pi/4,elevation=.28,
        title="Phase C3 | lateral F7/F8/P7/P8 sensitivity (anatomy UNVERIFIED)")
    geom=GeometryBasics.Mesh([Point3f(P[:,i]...) for i in axes(P,2)],
        [GeometryBasics.TriangleFace{Int32}(t...) for t in F])
    mesh!(ax,geom,color=RGBf(.72,.77,.82),shading=true)
    hidedecorations!(ax);hidespines!(ax)
    changing=["F7","F8","P7","P8"]
    fixed=sort([k for k in keys(final) if k!="FPZ" && !(k in changing)])
    scatter!(ax,[Point3f(final[k]...) for k in fixed],color=:dodgerblue,markersize=17)
    scatter!(ax,[Point3f(final[k]...) for k in changing],color=:orange,markersize=23)
    candidate=Observable([Point3f(choices[k][0.70]...) for k in changing])
    scatter!(ax,candidate,color=:limegreen,markersize=28,strokecolor=:black,strokewidth=1)
    labels=text!(ax,candidate,text=["$k candidate" for k in changing],fontsize=16,color=:black)
    routes=Any[]
    for (lab,ids) in sort(collect(paths),by=first)
        push!(routes,lines!(ax,[Point3f(P[:,i]...) for i in ids],
            color=startswith(lab,"F") ? :green3 : :purple,linewidth=4))
    end
    refnames=[k for k in changing if haskey(reference,k)]
    compare=scatter!(ax,[Point3f(reference[k]...) for k in refnames],color=:magenta,
        marker=:xcross,markersize=20,visible=false)
    controls=fig[2,1]=GridLayout()
    for (j,(lab,az,el)) in enumerate((("Front",pi/2,.12),("Side",0.,.15),
        ("Back",-pi/2,.12),("Top",pi/2,pi/2-.03),("Three-quarter",pi/4,.28)))
        b=Button(fig,label=lab);controls[1,j]=b
        on(b.clicks) do _
            ax.azimuth[]=az;ax.elevation[]=el
        end
    end
    current=Ref(3)  # 0.70 is original B4
    b=Button(fig,label="Next fraction (0.50 / 0.60 / 0.70 / 0.80 / 0.90)")
    controls[1,6]=b
    on(b.clicks) do _
        current[]=mod1(current[]+1,length(FRACTIONS))
        f=FRACTIONS[current[]]
        candidate[]=[Point3f(choices[k][f]...) for k in changing]
        @printf("Visual fraction %.2f selected; no montage write\n",f)
    end
    b=Button(fig,label="Toggle paths");controls[1,7]=b
    on(b.clicks) do _
        for p in routes;p.visible[]=!p.visible[];end
    end
    b=Button(fig,label="Toggle Stage19");controls[1,8]=b
    on(b.clicks) do _;compare.visible[]=!compare.visible[];end
    b=Button(fig,label="Toggle labels");controls[1,9]=b
    on(b.clicks) do _;labels.visible[]=!labels.visible[];end
    Label(fig[3,1],"Blue: fixed 28 montage | Orange: existing B7 lateral | Green: C3 candidates | Purple/green: paths | Magenta: Stage19 optional | NO PNG",fontsize=14)
    display(fig)
    ACTIVE_VIEW[]=fig
end
end # module
PhaseC3LateralAnchorSensitivity.run()
