module PhaseB4LateralScalp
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
const TARGETS = [
    ("F7","F3",-1), ("F8","F4",1),
    ("P7","P3",-1), ("P8","P4",1),
]

function montage_labels()
    path=joinpath(ROOT,"bem","electrodes_mapped.csv")
    isfile(path) || error("Missing target montage labels: $path")
    rows,h=read_csv(path)
    li=get(h,"label",1)
    Set(uppercase(strip(string(rows[i,li]))) for i in axes(rows,1))
end

function select_endpoint(P,comp,anchor,side,lab)
    # Geometry-only target: move laterally and downward on the same broad
    # anterior/posterior band, not toward a known electrode location.
    x0,y0,z0=anchor
    tx=x0 + side*29.0
    tz=z0 - 39.0
    cand=Int[]
    for i in comp
        x,y,z=P[:,i]
        if side*(x-x0)>8 && abs(y-y0)<26 && z<z0-12 && z>-23
            push!(cand,i)
        end
    end
    isempty(cand) && error("$lab: no suitable lateral surface endpoint from anchor $anchor. Verify coordinate axes/working region.")
    # Target is an extrapolated geometric vector, not reference montage data.
    score(i)=begin
        x,y,z=P[:,i]
        ((x-tx)/28)^2 + ((y-y0)/14)^2 + ((z-tz)/25)^2
    end
    cand[argmin(score.(cand))]
end

function run()
    println("\n=== PHASE B4: REALISTIC-STL LATERAL CANDIDATE TEST ===")
    sites=read_positions(joinpath(ROOT,"phaseB3_intermediate_sites.csv"))
    allnames=montage_labels()
    missing=sort(collect(setdiff(allnames,Set(keys(sites)))))
    println("Input B3 site count: $(length(sites))")
    println("Target montage labels: $(length(allnames))")
    println("Labels not yet derived: $(join(missing, ", "))")
    candidates=[t for t in TARGETS if t[1] in allnames && !haskey(sites,t[1])]
    println("This experiment targets: $(join(first.(candidates), ", "))")
    isempty(candidates) && error("None of F7/F8/P7/P8 need computation. Inspect remaining label list for next phase.")

    P,F=registered_mesh();G=surface_graph(P,F)
    active=[i for i in axes(P,2) if P[3,i]>-25 && !isempty(G[i])]
    tree=KDTree(P[:,active])
    czlocal,_=nn(tree,sites["CZ"])
    comp=component(G,active[czlocal])
    ct=KDTree(P[:,comp])
    function snap(p)
        j,g=nn(ct,p)
        return comp[j],g
    end
    @printf("Connected scalp: %d / %d working vertices\n",length(comp),size(P,2))

    new=Dict{String,Vector{Float64}}()
    routes=Dict{String,Vector{Int}}()
    rows=NamedTuple[]
    ref=optional_old() # evaluation ONLY
    for (lab,anchor_lab,sgn) in candidates
        haskey(sites,anchor_lab) || error("$lab missing anchor $anchor_lab")
        av,gap=snap(sites[anchor_lab])
        gap<=5 || error("$lab anchor $anchor_lab is too far from the working graph ($gap mm)")
        ev=select_endpoint(P,comp,sites[anchor_lab],sgn,lab)
        ids=route(G,P,av,ev;target_y=sites[anchor_lab][2],width=16.,lambda=5.)
        p,L=along(P,ids,0.70)
        # Surface path interpolation may lie within a mesh edge; local gap should be small.
        _,g=nn(ct,p)
        dx=p[1]-sites[anchor_lab][1]
        dz=p[3]-sites[anchor_lab][3]
        yd=maximum(abs(P[2,i]-sites[anchor_lab][2]) for i in ids)
        prior=haskey(ref,lab) ? norm(p-ref[lab]) : NaN
        if sgn*dx<=0 || dz>=0 || g>4 || yd>35
            @warn "$lab geometric candidate requires inspection" delta_lateral_mm=dx delta_height_mm=dz vertex_gap_mm=g max_AP_drift_mm=yd
        end
        new[lab]=p;routes[lab]=ids
        push!(rows,(lab=lab,anchor=anchor_lab,p=p,L=L,gap=g,delta_x=dx,delta_z=dz,yd=yd,prior=prior,endpoint=P[:,ev]))
        @printf("%-3s from %-3s | XYZ (%7.2f,%7.2f,%7.2f) mm | path %.1f mm | moved laterally %+6.2f, lower %+6.2f | path AP drift %.1f mm | Stage19 delta %s\n",
            lab,anchor_lab,p...,L,dx,dz,yd,isfinite(prior) ? @sprintf("%.2f mm",prior) : "n/a")
    end
    out=joinpath(ROOT,"phaseB4_lateral_sites.csv")
    merged=merge(copy(sites),new)
    open(out,"w") do io
        println(io,"label,x_mm,y_mm,z_mm,source")
        for lab in sort(collect(keys(merged)))
            p=merged[lab]
            @printf(io,"%s,%.6f,%.6f,%.6f,%s\n",lab,p...,haskey(new,lab) ? "B4_experimental_lateral_arc" : "B3_or_earlier")
        end
    end
    report=joinpath(ROOT,"phaseB4_lateral_diagnostics.csv")
    open(report,"w") do io
        println(io,"label,anchor,path_length_mm,working_vertex_gap_mm,lateral_shift_mm,height_shift_mm,max_AP_path_drift_mm,stage19_difference_mm,endpoint_x_mm,endpoint_y_mm,endpoint_z_mm")
        for r in rows
            @printf(io,"%s,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%s,%.6f,%.6f,%.6f\n",r.lab,r.anchor,r.L,r.gap,r.delta_x,r.delta_z,r.yd,
                isfinite(r.prior) ? @sprintf("%.6f",r.prior) : "",r.endpoint...)
        end
    end
    inventory=joinpath(ROOT,"phaseB4_channel_inventory.csv")
    open(inventory,"w") do io
        println(io,"label,status")
        for lab in sort(collect(allnames))
            println(io,"$lab,$(haskey(new,lab) ? "B4_candidate" : haskey(sites,lab) ? "B3_or_earlier" : "still_missing")")
        end
    end
    println("Saved: $out")
    println("Saved: $report")
    println("Saved: $inventory")
    println("Remaining after B4: $(join(sort(collect(setdiff(allnames,Set(keys(merged))))), ", "))")
    println("CAUTION: This is a geometry-only lateral extrapolation baseline, NOT standardized 10-10 localization.")
    println("CAUTION: Existing head fiducials remain unverified; reference montage never used for candidate construction.")
    viewer(P,F,sites,new,routes,ref)
end

function viewer(P,F,oldsites,new,routes,reference)
    GLMakie.activate!(inline=false)
    fig=Figure(size=(1460,940),backgroundcolor=:white)
    ax=Axis3(fig[1,1],aspect=:data,azimuth=pi/4,elevation=.28,
        title="Phase B4 | Lateral scalp hypotheses (F7/F8/P7/P8 if present)")
    geo=GeometryBasics.Mesh([Point3f(P[:,i]...) for i in axes(P,2)],
        [GeometryBasics.TriangleFace{Int32}(f...) for f in F])
    mesh!(ax,geo,color=RGBf(.70,.76,.82),shading=true)
    hidedecorations!(ax);hidespines!(ax)
    oldlabs=sort(collect(keys(oldsites)));newlabs=sort(collect(keys(new)))
    oldpts=[Point3f(oldsites[k]...) for k in oldlabs]
    newpts=[Point3f(new[k]...) for k in newlabs]
    scatter!(ax,oldpts,color=:dodgerblue,markersize=18)
    scatter!(ax,newpts,color=:orange,markersize=29,strokecolor=:black,strokewidth=0.6)
    txt=text!(ax,vcat(oldpts,newpts),text=vcat(oldlabs,newlabs),fontsize=17,color=:black)
    plots=Any[]
    for (lab,ids) in sort(collect(routes),by=first)
        c=startswith(lab,"F") ? :green3 : :purple
        push!(plots,lines!(ax,[Point3f(P[:,i]...) for i in ids],color=c,linewidth=4))
    end
    # Reference only for visual comparison (purple crosses may overlap paths).
    refnames=[lab for lab in newlabs if haskey(reference,lab)]
    compare=scatter!(ax,[Point3f(reference[lab]...) for lab in refnames],color=:magenta,
                     markersize=18,marker=:xcross,visible=false)
    ctrl=fig[2,1]=GridLayout()
    cams=(("Front",pi/2,.12),("Side",0.,.15),("Back",-pi/2,.12),
        ("Top",pi/2,pi/2-.03),("Three-quarter",pi/4,.28))
    for (i,(name,az,el)) in enumerate(cams)
        btn=Button(fig,label=name);ctrl[1,i]=btn
        on(btn.clicks) do _
            ax.azimuth[]=az;ax.elevation[]=el
        end
    end
    b=Button(fig,label="Toggle paths");ctrl[1,6]=b
    on(b.clicks) do _
        for x in plots; x.visible[]=!x.visible[]; end
    end
    b=Button(fig,label="Toggle labels");ctrl[1,7]=b
    on(b.clicks) do _;txt.visible[]=!txt.visible[];end
    b=Button(fig,label="Toggle prior reference");ctrl[1,8]=b
    on(b.clicks) do _;compare.visible[]=!compare.visible[];end
    png=joinpath(ROOT,"phaseB4_lateral_sites.png")
    b=Button(fig,label="Save PNG");ctrl[1,9]=b
    on(b.clicks) do _;save(png,fig);println("Saved: $png");end
    Label(fig[3,1],"Blue: previously calculated | Orange: new exploratory lateral | Green: F7/F8 routes | Purple: P7/P8 routes | Magenta: optional prior comparison",fontsize=14)
    display(fig);ACTIVE_VIEW[]=fig
    try
        save(png,fig);println("Saved visualization: $png")
    catch e
        @warn "PNG export failed" exception=(e,catch_backtrace())
    end
end
end # module
PhaseB4LateralScalp.run()
