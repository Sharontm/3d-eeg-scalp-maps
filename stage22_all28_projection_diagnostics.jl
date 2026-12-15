module Stage22ProjectionDiagnostics
using FileIO, MeshIO, GeometryBasics, GLMakie
using LinearAlgebra, Statistics, DelimitedFiles, NearestNeighbors, TOML, Printf
const ROOT = @__DIR__

function load_affine(filename)
    t=TOML.parsefile(filename)
    rows=t["affine_4x4_rows"]
    length(rows)==4 && all(length(r)==4 for r in rows) || error("Expected 4 affine rows")
    A=[Float64(rows[i][j]) for i=1:4,j=1:4]
    isapprox(A[4,:],[0.,0.,0.,1.],atol=1e-5) || error("Invalid last affine row")
    A
end
function trans(p,A)
    x,y,z=Float64(p[1]),Float64(p[2]),Float64(p[3])
    [A[1,1]*x+A[1,2]*y+A[1,3]*z+A[1,4],
     A[2,1]*x+A[2,2]*y+A[2,3]*z+A[2,4],
     A[3,1]*x+A[3,2]*y+A[3,3]*z+A[3,4]]
end

# Read the reference template. It is the only electrode-position source for
# prediction; withheld Stage19 / validation electrodes never enter this function.
function reference_montage(path)
    x,h=readdlm(path,',',Any,'\n';header=true)
    result=Dict{String,Vector{Float64}}()
    for i in axes(x,1)
        k=uppercase(strip(string(x[i,1])))
        haskey(result,k) && error("Repeated reference channel $k")
        result[k]=Float64.(vec(x[i,2:4]))
    end
    length(result)==28 || @warn "Template has $(length(result)) channels, not 28"
    result
end

function read_obj_vertices(path)
    p=Vector{NTuple{3,Float64}}()
    open(path) do io
        for line in eachline(io)
            startswith(line,"v ") || continue
            parts=split(line)
            length(parts)>=4 || continue
            push!(p,(parse(Float64,parts[2]),parse(Float64,parts[3]),parse(Float64,parts[4])))
        end
    end
    isempty(p) && error("No OBJ vertices in $path")
    hcat((collect(t) for t in p)...)
end

# Retain connectivity: this is voxel clustering of ALL original STL faces,
# never sparse triangle striding. A display/working copy; original unchanged.
function cluster_stl(raw,A; voxel=2.5)
    pts=GeometryBasics.coordinates(raw)
    faces=GeometryBasics.faces(raw)
    map=Dict{NTuple{3,Int32},Int32}()
    sums=Vector{Vector{Float64}}();counts=Int[]
    ids=Vector{Int32}(undef,length(pts))
    println("Clustering $(length(pts)) STL entries (voxel $voxel mm) ...")
    for i in eachindex(pts)
        q=trans(pts[i],A)
        key=(Int32(floor(q[1]/voxel)),Int32(floor(q[2]/voxel)),Int32(floor(q[3]/voxel)))
        j=get(map,key,Int32(0))
        if j==0
            push!(sums,q);push!(counts,1)
            j=Int32(length(sums));map[key]=j
        else
            sums[j].+=q;counts[j]+=1
        end
        ids[i]=j
    end
    P=hcat((sums[i]./counts[i] for i in eachindex(sums))...)
    F=NTuple{3,Int32}[];seen=Set{NTuple{3,Int32}}()
    for f in faces
        length(f)==3 || continue
        a,b,c=ids[f[1]],ids[f[2]],ids[f[3]]  # OffsetInteger indexes directly
        (a==b||b==c||a==c) && continue
        v=sort(Int32[a,b,c]);sig=(v[1],v[2],v[3])
        sig in seen && continue
        push!(seen,sig);push!(F,(a,b,c))
    end
    println("Working STL: $(size(P,2)) vertices, $(length(F)) triangles")
    P,F
end

function scalp_component(P,F; floor=-25.0, maxedge=11.0)
    n=size(P,2); G=[Int[] for _ in 1:n]
    for (a0,b0,c0) in F
        a,b,c=Int(a0),Int(b0),Int(c0)
        for (u,v) in ((a,b),(b,c),(c,a))
            (P[3,u]>=floor && P[3,v]>=floor) || continue
            norm(P[:,u]-P[:,v])<=maxedge || continue
            push!(G[u],v);push!(G[v],u)
        end
    end
    eligible=[i for i in 1:n if P[3,i]>=floor && !isempty(G[i])]
    isempty(eligible) && error("No upper scalp graph: check registration/orientation")
    seed=eligible[argmax(P[3,eligible])]
    seen=falses(n);seen[seed]=true
    queue=Int[seed]; pos=1
    while pos<=length(queue)
        i=queue[pos];pos+=1
        for j in G[i]
            if !seen[j]
                seen[j]=true;push!(queue,j)
            end
        end
    end
    # Only use the main scalp component, excluding disconnected face/neck islands.
    candidates=[i for i in eligible if seen[i]]
    length(candidates)>=1000 || error("Scalp component too small ($(length(candidates))); inspect mesh")
    println("Connected upper-scalp region: $(length(candidates)) / $n vertices")
    candidates
end

function read_stage21(path)
    isfile(path) || error("Missing Stage21 export: $path. Run Stage21 first.")
    body, hdr=readdlm(path, ',', Any, '\n'; header=true)
    cols=Dict(lowercase(strip(string(n)))=>i for (i,n) in enumerate(vec(hdr)))
    required=("label","x_mm","y_mm","z_mm","pre_projection_x_mm", "pre_projection_y_mm", "pre_projection_z_mm", "projection_gap_mm")
    for key in required
        haskey(cols,key) || error("Missing Stage21 CSV column: $key")
    end
    rows=NamedTuple[]
    num(v)=v isa Number ? Float64(v) : parse(Float64, strip(string(v)))
    for i in axes(body,1)
        k=uppercase(strip(string(body[i,cols["label"]])))
        p=[num(body[i,cols[c]]) for c in ("x_mm","y_mm","z_mm")]
        q=[num(body[i,cols[c]]) for c in ("pre_projection_x_mm","pre_projection_y_mm","pre_projection_z_mm")]
        gap=num(body[i,cols["projection_gap_mm"]])
        push!(rows,(label=k,pos=p,query=q,gap=gap))
    end
    length(rows)==28 || @warn "Expected 28 channels; read $(length(rows))"
    length(unique(r.label for r in rows))==length(rows) || error("Repeated EEG channel labels")
    rows
end

function qa(rows, P, candidateids)
    tree=KDTree(P[:,candidateids])
    records=NamedTuple[]
    max_reconstruction=0.0
    for r in rows
        ix, snap=nn(tree,r.pos)
        projection=norm(r.pos-r.query)
        inconsistency=abs(projection-r.gap)
        max_reconstruction=max(max_reconstruction,inconsistency)
        # The Stage21 outputs are selected working-mesh vertices, subject to
        # CSV rounding and possibly different voxel clustering.
        nearest_idx=candidateids[ix]
        working_gap=norm(P[:,nearest_idx]-r.pos)
        m=match(r"(\d+)$",r.label)
        wrong=false
        if !isnothing(m)
            desired=isodd(parse(Int,m.captures[1])) ? -1 : 1
            wrong=desired*r.pos[1] <= 0.0
        end
        flags=String[]
        r.gap>10.0 && push!(flags,"QUERY_TO_SCALP_GT10")
        5.0<r.gap<=10.0 && push!(flags,"QUERY_TO_SCALP_GT5")
        working_gap>3.5 && push!(flags,"FAR_FROM_CZ_COMPONENT")
        wrong && push!(flags,"LEFT_RIGHT_SIGN")
        inconsistency>0.15 && push!(flags,"CSV_PROJECTION_GAP_MISMATCH")
        push!(records,(label=r.label,p=r.pos,q=r.query,gap=r.gap,
                       working_gap=working_gap,wrong=wrong,
                       flags=isempty(flags) ? "OK" : join(flags,";")))
    end
    records
end

function csv_output(records,path)
    open(path,"w") do io
        println(io,"label,x_mm,y_mm,z_mm,unprojected_x_mm,unprojected_y_mm,unprojected_z_mm,projection_gap_mm,cz_component_vertex_gap_mm,lr_sign_warning,qa_flags")
        for r in records
            @printf(io,"%s,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%s,%s\n",
                    r.label,r.p...,r.q...,r.gap,r.working_gap,r.wrong,r.flags)
        end
    end
    println("Saved: $path")
end

function view(P,F,records)
    GLMakie.activate!(inline=false)
    pts=[Point3f(P[1,i],P[2,i],P[3,i]) for i in axes(P,2)]
    faces=[GeometryBasics.TriangleFace{Int32}(f...) for f in F]
    fig=Figure(size=(1390,880),backgroundcolor=:white)
    ax=Axis3(fig[1,1],title="Stage 22 | Realistic STL projection diagnostics",aspect=:data,
             azimuth=pi/2,elevation=0.15)
    mesh!(ax,GeometryBasics.Mesh(pts,faces),color=RGBf(.75,.79,.84),shading=true)
    hidedecorations!(ax);hidespines!(ax)
    p=[Point3f(r.p...) for r in records]
    query=[Point3f(r.q...) for r in records]
    colors=[r.gap>10.0 ? :red : r.gap>5.0 ? :orange : :dodgerblue for r in records]
    scatter!(ax,p,color=colors,markersize=19)
    textplot=text!(ax,p,text=[r.label for r in records],fontsize=13,color=:black,align=(:left,:bottom))
    qplot=scatter!(ax,query,color=(:purple,0.65),markersize=12)
    qplot.visible[]=false
    # Show pre- and post-projection line segments for visibly displaced sites.
    links=Point3f[]
    for r in records
        if r.gap>5.0
            push!(links,Point3f(r.q...)); push!(links,Point3f(r.p...))
        end
    end
    linkplot=isempty(links) ? nothing : linesegments!(ax,links,color=:purple,linewidth=2)
    if linkplot!==nothing
        linkplot.visible[]=false
    end
    controls=fig[2,1]=GridLayout()
    cameras=(("Front",pi/2,0.15),("Side",0.0,0.15),("Back",-pi/2,0.15),
             ("Top",pi/2,pi/2-0.03),("Three-quarter",pi/4,0.3))
    for (j,(title,az,el)) in enumerate(cameras)
        b=Button(fig,label=title);controls[1,j]=b
        on(b.clicks) do _
            ax.azimuth[]=az;ax.elevation[]=el
        end
    end
    toggle_label=Button(fig,label="Toggle labels");controls[1,6]=toggle_label
    on(toggle_label.clicks) do _
        textplot.visible[]=!textplot.visible[]
    end
    toggle_query=Button(fig,label="Toggle purple queries/lines");controls[1,7]=toggle_query
    on(toggle_query.clicks) do _
        qplot.visible[]=!qplot.visible[]
        linkplot===nothing || (linkplot.visible[]=!linkplot.visible[])
    end
    savebtn=Button(fig,label="Save PNG");controls[1,8]=savebtn
    on(savebtn.clicks) do _
        out=joinpath(ROOT,"stage22_projection_diagnostics.png")
        save(out,fig)
        println("Saved: $out")
    end
    Label(fig[3,1],"Blue <= 5 mm | orange 5-10 mm | red > 10 mm | purple = optional pre-projection locations and changes",fontsize=14)
    display(GLMakie.Screen(),fig)
end

function run()
    println("\n=== STAGE 22: REALISTIC-STL 28-CHANNEL PROJECTION AUDIT ===")
    file=joinpath(ROOT,"stage21_predicted_all28.csv")
    rows=read_stage21(file)
    head=get(ENV,"STAGE22_HEAD",joinpath(ROOT,"head_model","realistic_head.stl"))
    reg=get(ENV,"STAGE22_REGISTRATION",joinpath(ROOT,"registration_scalp_refined.toml"))
    if head!=joinpath(ROOT,"head_model","realistic_head.stl") && !haskey(ENV,"STAGE22_REGISTRATION")
        error("A new head requires its own anatomical registration.")
    end
    voxel=parse(Float64,get(ENV,"STAGE22_VOXEL_MM","2.5"))
    P,F=cluster_stl(FileIO.load(head),load_affine(reg);voxel=voxel)
    candidates=scalp_component(P,F)
    records=qa(rows,P,candidates)
    ordered=sort(records;by=r->-r.gap)
    println("Projection gaps (mm):")
    for r in ordered
        @printf("  %-5s %7.2f mm | component gap %5.2f mm | %s\n",r.label,r.gap,r.working_gap,r.flags)
    end
    distances=[r.gap for r in records]
    @printf("Median/max query-to-scalp: %.2f / %.2f mm\n",median(distances),maximum(distances))
    println("Large projection queries (>5 mm): ",count(r->r.gap>5.0, records)," / ",length(records))
    println("Very large queries (>10 mm): ",count(r->r.gap>10.0, records)," / ",length(records))
    println("Disconnected/scalp-component warnings: ",count(r->r.working_gap>3.5,records))
    println("Left/right warnings: ",count(r->r.wrong,records))
    csv_output(records,joinpath(ROOT,"stage22_projection_diagnostics.csv"))
    println("NOTE: This identifies geometry transfer weaknesses; it does NOT measure anatomical 10-20 accuracy.")
    println("NOTE: >5 and >10 mm are EXPLORATORY QA thresholds, not clinical tolerances.")
    view(P,F,records)
end
run()
end
