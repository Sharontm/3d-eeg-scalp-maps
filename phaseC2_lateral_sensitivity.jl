module PhaseC2LateralSensitivity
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


# C2 is an explicitly diagnostic experiment. None of the candidate positions
# replace the B7 positions; choose a method only after independent validation.
const FRACTIONS = (0.30, 0.45, 0.55, 0.65)
const TARGET_PAIRS = (("PO7","P7","O1"),("PO8","P8","O2"))

function run()
    println("\n=== PHASE C2: LATERAL PO POSITION SENSITIVITY (NO OVERWRITES) ===")
    final=read_positions(joinpath(ROOT,"phaseB7_all28_candidates.csv"))
    base=read_positions(joinpath(ROOT,"phaseB6_frontopolar_occipital_sites.csv"))
    montage=target_labels()
    all(l in keys(final) for l in montage) || error("B7 must contain every target montage label")
    baseline=optional_old() # evaluation ONLY
    P,F=registered_mesh()
    G=surface_graph(P,F)
    active=[i for i in axes(P,2) if P[3,i]>-25 && !isempty(G[i])]
    seed_tree=KDTree(P[:,active])
    seed_idx,_=nn(seed_tree,final["CZ"])
    connected=component(G,active[seed_idx])
    tree=KDTree(P[:,connected])
    snap(q)=begin idx,d=nn(tree,q);(connected[idx],d) end
    @printf("Connected scalp: %d / %d simplified vertices\n",length(connected),size(P,2))

    # PO3 and PO4 stay FIXED so the effect of only changing PO7/PO8 is clear.
    candidates=Dict{String,Dict{Float64,Vector{Float64}}}()
    paths=Dict{String,Vector{Int}}()
    arc_lengths=Dict{String,Float64}()
    for (name,start,finish) in TARGET_PAIRS
        a,ga=snap(base[start]);b,gb=snap(base[finish])
        max(ga,gb)<5 || error("$name endpoint gap exceeds 5 mm; check input mesh")
        ids=shortest_surface_path(G,a,b)
        paths[name]=ids
        d=Dict{Float64,Vector{Float64}}()
        for f in FRACTIONS
            q,L=along(P,ids,f)
            d[f]=q
            arc_lengths[name]=L
        end
        candidates[name]=d
        @printf("  %-3s: %s to %s; length %.2f mm, max endpoint gap %.2f mm\n",name,start,finish,arc_lengths[name],max(ga,gb))
    end

    # Evaluate fractions in matched L/R pairs, not individual cherry-picking.
    reports=NamedTuple[]
    println("\nFraction | P7-PO7 | P8-PO8 | PO3-PO7 | PO4-PO8 | nearest-other min | L/R mirror gap | Stage19 delta PO7/PO8")
    for f in FRACTIONS
        l=candidates["PO7"][f];r=candidates["PO8"][f]
        d1=norm(final["P7"]-l);d2=norm(final["P8"]-r)
        d3=norm(final["PO3"]-l);d4=norm(final["PO4"]-r)
        # Detect NEW collisions against every target other than the two changing positions.
        fixed=[key for key in montage if !(key in ("PO7","PO8"))]
        nearest=min(minimum(norm(l-final[k]) for k in fixed),
                    minimum(norm(r-final[k]) for k in fixed), norm(l-r))
        mirror=norm([-l[1],l[2],l[3]]-r)
        delta7=haskey(baseline,"PO7") ? norm(l-baseline["PO7"]) : NaN
        delta8=haskey(baseline,"PO8") ? norm(r-baseline["PO8"]) : NaN
        extra=sum(norm(candidates[k][f]-final[k]) for k in ("PO7","PO8"))
        push!(reports,(f=f,d1=d1,d2=d2,d3=d3,d4=d4,nearest=nearest,mirror=mirror,
            delta7=delta7,delta8=delta8,mean_shift=extra/2))
        @printf(" %.2f    | %6.2f  | %6.2f  | %6.2f   | %6.2f   | %6.2f            | %6.2f          | %s / %s\n",
            f,d1,d2,d3,d4,nearest,mirror,
            isfinite(delta7) ? @sprintf("%.1f",delta7) : "n/a",
            isfinite(delta8) ? @sprintf("%.1f",delta8) : "n/a")
    end

    out=joinpath(ROOT,"phaseC2_PO_fraction_sensitivity.csv")
    open(out,"w") do io
        println(io,"fraction,P7_PO7_mm,P8_PO8_mm,PO3_PO7_mm,PO4_PO8_mm,nearest_other_mm,mirror_mismatch_mm,stage19_PO7_mm,stage19_PO8_mm,mean_shift_from_B7_mm,PO7_x_mm,PO7_y_mm,PO7_z_mm,PO8_x_mm,PO8_y_mm,PO8_z_mm")
        for x in reports
            p=candidates["PO7"][x.f];q=candidates["PO8"][x.f]
            @printf(io,"%.2f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%s,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                x.f,x.d1,x.d2,x.d3,x.d4,x.nearest,x.mirror,
                isfinite(x.delta7) ? @sprintf("%.6f",x.delta7) : "",
                isfinite(x.delta8) ? @sprintf("%.6f",x.delta8) : "",x.mean_shift,p...,q...)
        end
    end
    println("\nSaved sensitivity table: $out")
    println("NO candidate positions were automatically selected or written to the 28-channel montage.")
    println("F7/F8 Stage19 differences (~39 mm) remain unresolved. Do NOT infer they are wrong from Stage19 alone.")
    println("Reference fiducials and inion remain unverified; this is geometric sensitivity, NOT clinical validation.")
    println("Viewer is interactive. No screenshots saved.")
    show_view(P,F,final,candidates,paths,baseline,sort(collect(montage)))
end

function show_view(P,F,final,candidates,paths,baseline,labels)
    GLMakie.activate!(inline=false)
    fig=Figure(size=(1460,940),backgroundcolor=:white)
    ax=Axis3(fig[1,1],aspect=:data,azimuth=pi/4,elevation=.28,
        title="Phase C2 | PO7/PO8 sensitivity on REALISTIC STL (unverified)")
    geom=GeometryBasics.Mesh([Point3f(P[:,i]...) for i in axes(P,2)],
        [GeometryBasics.TriangleFace{Int32}(t...) for t in F])
    mesh!(ax,geom,color=RGBf(.72,.77,.82),shading=true)
    hidedecorations!(ax);hidespines!(ax)
    fixed=[k for k in labels if !(k in ("PO7","PO8"))]
    scatter!(ax,[Point3f(final[k]...) for k in fixed],color=:dodgerblue,markersize=17)
    scatter!(ax,[Point3f(final[k]...) for k in ("PO7","PO8")],color=:orange,markersize=25)
    positions=Observable([Point3f(candidates[k][0.30]...) for k in ("PO7","PO8")])
    markers=scatter!(ax,positions,color=:limegreen,markersize=29,
        strokecolor=:black,strokewidth=1)
    labelpos=Observable([Point3f(candidates[k][0.30]...) for k in ("PO7","PO8")])
    labplot=text!(ax,labelpos,text=["PO7 candidate","PO8 candidate"],fontsize=17,color=:black)
    # Full PO path overlays; these are GRAPH paths on simplified realistic STL.
    route_plots=Any[]
    for k in ("PO7","PO8")
        plot=lines!(ax,[Point3f(P[:,i]...) for i in paths[k]],
            color=k=="PO7" ? :purple : :darkgreen,linewidth=4)
        push!(route_plots,plot)
    end
    compare= scatter!(ax,[Point3f(baseline[k]...) for k in labels if haskey(baseline,k)],
        color=:magenta,marker=:xcross,markersize=15,visible=false)
    controls=fig[2,1]=GridLayout()
    for (j,(lab,az,el)) in enumerate((("Front",pi/2,.12),("Side",0.,.15),
        ("Back",-pi/2,.12),("Top",pi/2,pi/2-.03),("Three-quarter",pi/4,.28)))
        b=Button(fig,label=lab);controls[1,j]=b
        on(b.clicks) do _
            ax.azimuth[]=az;ax.elevation[]=el
        end
    end
    # Click to cycle prespecified fractions; viewer does not update any CSV.
    idx=Ref(1)
    selection=Button(fig,label="Next PO fraction (0.30 -> 0.45 -> 0.55 -> 0.65)")
    controls[1,6]=selection
    on(selection.clicks) do _
        idx[]=mod1(idx[]+1,length(FRACTIONS))
        f=FRACTIONS[idx[]]
        positions[]=[Point3f(candidates[k][f]...) for k in ("PO7","PO8")]
        labelpos[]=positions[]
        @printf("Visual candidate fraction: %.2f; PO7 and PO8 updated (NO montage write)\n",f)
    end
    b=Button(fig,label="Toggle paths");controls[1,7]=b
    on(b.clicks) do _
        for p in route_plots;p.visible[]=!p.visible[];end
    end
    b=Button(fig,label="Toggle Stage19");controls[1,8]=b
    on(b.clicks) do _;compare.visible[]=!compare.visible[];end
    b=Button(fig,label="Toggle candidate labels");controls[1,9]=b
    on(b.clicks) do _;labplot.visible[]=!labplot.visible[];end
    Label(fig[3,1],"Blue: fixed target sites | Orange: original B7 PO7/8 | Green: fraction candidate | Magenta: Stage19 optional | NO PNG",fontsize=14)
    display(fig)
    ACTIVE_VIEW[]=fig
end
end # module
PhaseC2LateralSensitivity.run()
