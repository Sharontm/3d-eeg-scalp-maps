module PhaseB5CentralLateral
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



# No existing lateral electrode coordinates, reference target positions, or measured
# electrode data are used for estimation. These are geometric path hypotheses.

# No Stage19 coordinates enter estimation, only withheld comparison.
const TARGETS = [("C5","C3",-1),("C6","C4",1)]
function target_labels()
    v,h=read_csv(joinpath(ROOT,"bem","electrodes_mapped.csv"))
    col=get(h,"label",1)
    Set(uppercase(strip(string(v[i,col]))) for i in axes(v,1))
end

function select_central_endpoint(P,comp,anchor,side,lab)
    # Central-coronal geometry extrapolation: outward and downward relative to C3/C4.
    # These are prespecified geometric targets, NOT standard 10-10 measurements.
    x0,y0,z0=anchor
    tx=x0+side*25.0
    tz=z0-37.0
    cand=Int[]
    for i in comp
        x,y,z=P[:,i]
        if side*(x-x0)>8 && abs(y-y0)<23 && z<z0-12 && z>-23
            push!(cand,i)
        end
    end
    isempty(cand) && error("$lab: no candidate endpoint in the connected scalp. Inspect mesh, axes and anchor.")
    score(i)=begin
        x,y,z=P[:,i]
        ((x-tx)/25)^2+((y-y0)/13)^2+((z-tz)/21)^2
    end
    cand[argmin(score.(cand))]
end

function run()
    println("\n=== PHASE B5: C5/C6 REALISTIC-STL CENTRAL-LATERAL EXPERIMENT ===")
    basefile=joinpath(ROOT,"phaseB4_lateral_sites.csv")
    old=read_positions(basefile)
    labels=target_labels()
    println("Input B4 site count: $(length(old)); target montage: $(length(labels))")
    missing=sort(collect(setdiff(labels,Set(Base.keys(old)))))
    println("Remaining input labels: $(join(missing, ", "))")
    targets=[t for t in TARGETS if t[1] in labels && !haskey(old,t[1])]
    isempty(targets) && error("No missing C5/C6 channels; check B4 file and target labels.")

    P,F=registered_mesh(); G=surface_graph(P,F)
    active=[i for i in axes(P,2) if P[3,i]>-25 && !isempty(G[i])]
    t0=KDTree(P[:,active]); czidx,_=nn(t0,old["CZ"])
    comp=component(G,active[czidx]); tree=KDTree(P[:,comp])
    println("Cz-connected scalp component: $(length(comp)) / $(size(P,2)) vertices")
    snap(p)=begin j,g=nn(tree,p);(comp[j],g) end

    new=Dict{String,Vector{Float64}}()
    paths=Dict{String,Vector{Int}}()
    results=NamedTuple[]
    comparison=optional_old() # evaluation only
    for (lab,anchorlabel,side) in targets
        haskey(old,anchorlabel) || error("$lab requires anchor $anchorlabel")
        p0=old[anchorlabel]
        ai,ag=snap(p0)
        ag<5 || error("$anchorlabel is $(round(ag,digits=2)) mm from working component")
        ei=select_central_endpoint(P,comp,p0,side,lab)
        ids=route(G,P,ai,ei;target_y=p0[2],width=16.,lambda=6.)
        q,L=along(P,ids,0.80)
        _,gap=nn(tree,q)
        dy=maximum(abs(P[2,i]-p0[2]) for i in ids)
        prior=haskey(comparison,lab) ? norm(q-comparison[lab]) : NaN
        sx=side*(q[1]-p0[1]); dz=q[3]-p0[3]
        warn=(sx<=7 || dz>=-8 || gap>4 || dy>28 || (isfinite(prior) && prior>20))
        new[lab]=q;paths[lab]=ids
        push!(results,(label=lab,anchor=anchorlabel,point=q,length=L,vertex_gap=gap,side_move=sx,height_move=dz,
                       ap_drift=dy,old_difference=prior,warn=warn))
        @printf("%-3s from %s | xyz (%7.2f, %7.2f, %7.2f) mm | path %.2f mm | outward %.2f | lower %.2f | drift %.2f | prior %s | %s\n",
            lab,anchorlabel,q...,L,sx,-dz,dy,isfinite(prior) ? @sprintf("%.2f mm",prior) : "n/a",warn ? "REVIEW" : "geometric checks OK")
    end
    merged=merge(copy(old),new)
    out=joinpath(ROOT,"phaseB5_central_lateral_sites.csv")
    open(out,"w") do io
        println(io,"label,x_mm,y_mm,z_mm,source")
        for lab in sort(collect(Base.keys(merged)))
            p=merged[lab]
            @printf(io,"%s,%.6f,%.6f,%.6f,%s\n",lab,p...,haskey(new,lab) ? "B5_experimental_central_lateral" : "B4_or_earlier")
        end
    end
    diag=joinpath(ROOT,"phaseB5_central_lateral_diagnostics.csv")
    open(diag,"w") do io
        println(io,"label,anchor,path_length_mm,working_vertex_gap_mm,outward_move_mm,downward_move_mm,max_AP_drift_mm,stage19_difference_mm,needs_review")
        for r in results
            @printf(io,"%s,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%s,%s\n",r.label,r.anchor,r.length,r.vertex_gap,r.side_move,-r.height_move,r.ap_drift,
                isfinite(r.old_difference) ? @sprintf("%.6f",r.old_difference) : "",string(r.warn))
        end
    end
    remaining=sort(collect(setdiff(labels,Set(Base.keys(merged)))))
    println("Saved: $out")
    println("Saved: $diag")
    println("Candidates now: $(length(merged)) / $(length(labels)); remaining $(join(remaining, ", "))")
    println("NOTE: C5/C6 are exploratory central-lateral surface hypotheses, NOT validated 10-10 sites.")
    println("NOTE: B4's F7/F8 and P7/P8 large offsets remain unresolved.")
    println("NOTE: No screenshots will be saved by this script.")
    viewer(P,F,old,new,paths,comparison,results)
end

function viewer(P,F,oldsites,new,paths,reference,results)
    GLMakie.activate!(inline=false)
    fig=Figure(size=(1460,940),backgroundcolor=:white)
    ax=Axis3(fig[1,1],aspect=:data,azimuth=pi/4,elevation=.28,
        title="Phase B5 | Experimental C5/C6 on REALISTIC STL (anatomy unverified)")
    geom=GeometryBasics.Mesh([Point3f(P[:,i]...) for i in axes(P,2)],
        [GeometryBasics.TriangleFace{Int32}(f...) for f in F])
    mesh!(ax,geom,color=RGBf(.70,.76,.82),shading=true)
    hidedecorations!(ax);hidespines!(ax)
    oldlabs=sort(collect(Base.keys(oldsites)))
    newlabs=sort(collect(Base.keys(new)))
    blue=[Point3f(oldsites[k]...) for k in oldlabs]
    orange=[Point3f(new[k]...) for k in newlabs]
    scatter!(ax,blue,color=:dodgerblue,markersize=17)
    scatter!(ax,orange,color=:orange,markersize=28,strokecolor=:black,strokewidth=.7)
    labels=text!(ax,vcat(blue,orange),text=vcat(oldlabs,newlabs),fontsize=16,color=:black)
    routeplots=Any[]
    for (lab,ids) in sort(collect(paths),by=first)
        color=lab=="C5" ? :green3 : :purple
        push!(routeplots,lines!(ax,[Point3f(P[:,i]...) for i in ids],color=color,linewidth=4))
    end
    oldcomp=[lab for lab in newlabs if haskey(reference,lab)]
    prior=scatter!(ax,[Point3f(reference[lab]...) for lab in oldcomp],color=:magenta,
         markersize=22,marker=:xcross,visible=false)
    ctrl=fig[2,1]=GridLayout()
    for (j,(lab,az,el)) in enumerate((("Front",pi/2,.12),("Side",0.,.15),
                            ("Back",-pi/2,.12),("Top",pi/2,pi/2-.03),("Three-quarter",pi/4,.28)))
        b=Button(fig,label=lab);ctrl[1,j]=b
        on(b.clicks) do _
            ax.azimuth[]=az;ax.elevation[]=el
        end
    end
    b=Button(fig,label="Toggle paths");ctrl[1,6]=b
    on(b.clicks) do _
        for p in routeplots;p.visible[]=!p.visible[];end
    end
    b=Button(fig,label="Toggle labels");ctrl[1,7]=b
    on(b.clicks) do _;labels.visible[]=!labels.visible[];end
    b=Button(fig,label="Toggle Stage19 comparison");ctrl[1,8]=b
    on(b.clicks) do _;prior.visible[]=!prior.visible[];end
    Label(fig[3,1],"Blue: 19 prior B4 sites | Orange: experimental C5/C6 | Green/purple: scalp routes | Magenta: Stage19 comparison | NO PNG export",fontsize=14)
    display(fig)
    ACTIVE_VIEW[]=fig
end
end # module
PhaseB5CentralLateral.run()
