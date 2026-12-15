module PhaseC18FinalIntegration
using FileIO, MeshIO, GeometryBasics, GLMakie
using TOML, DelimitedFiles, Statistics, LinearAlgebra, Printf, NearestNeighbors, SHA
const ROOT = @__DIR__
const ACTIVE_VIEW = Ref{Any}(nothing)
const FRAME = "registered_realistic_stl_mm"
const CLOSE_GAP_MM = 23.0  # exploratory QA screen, not an EEG placement standard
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

function target_labels()
    v,h=read_csv(joinpath(ROOT,"bem","electrodes_mapped.csv"))
    col=get(h,"label",1)
    Set(uppercase(strip(string(v[i,col]))) for i in axes(v,1))
end

function allpairs(positions,labels)
    pairs=Tuple{String,String,Float64}[]
    for i in 1:(length(labels)-1), j in (i+1):length(labels)
        push!(pairs,(labels[i],labels[j],norm(positions[labels[i]]-positions[labels[j]])))
    end
    sort!(pairs,by=t->t[3]);pairs
end

const PAIRS = [("FP1","FP2"),("F3","F4"),("F7","F8"),
 ("FC3","FC4"),("C3","C4"),("C5","C6"),("P3","P4"),
 ("P7","P8"),("O1","O2"),("PO3","PO4"),("PO7","PO8")]

function mirror_summary(pos)
    deviations=Float64[]
    for (a,b) in PAIRS
        if haskey(pos,a) && haskey(pos,b)
            v=pos[a];q=pos[b]
            push!(deviations,norm([-v[1]-q[1],v[2]-q[2],v[3]-q[3]]))
        end
    end
    isempty(deviations) ? NaN : mean(deviations)
end


function summary(pos, labels)
    p=allpairs(pos,labels)
    return (min=p[1][3], closest=p[1][1]*"/"*p[1][2],
            close=[q for q in p if q[3]<CLOSE_GAP_MM],
            symmetry=mirror_summary(pos))
end

function csv_safe(s)
    v=string(s)
    if occursin(',',v) || occursin('"',v) || occursin('\n',v)
        return "\""*replace(v,"\""=>"\"\"")*"\""
    end
    v
end

function emit_positions(path,pos,labels,variant)
    open(path,"w") do io
        println(io,"label,x_mm,y_mm,z_mm")
        for k in labels
            p=pos[k]
            @printf(io,"%s,%.6f,%.6f,%.6f\n",k,p[1],p[2],p[3])
        end
    end
end

function export_files(b7,c16,labels,landmark_status)
    out=joinpath(ROOT,"phaseC18_exports")
    mkpath(out)
    b7path=joinpath(out,"B7_28_electrodes.csv")
    c16path=joinpath(out,"C16_28_electrodes.csv")
    emit_positions(b7path,b7,labels,"B7_geometry_baseline")
    emit_positions(c16path,c16,labels,"C16_landmark_conditioned_experimental")
    comparison=joinpath(out,"B7_C16_28_comparison.csv")
    open(comparison,"w") do io
        println(io,"label,b7_x_mm,b7_y_mm,b7_z_mm,c16_x_mm,c16_y_mm,c16_z_mm,c16_minus_b7_mm,coordinate_frame")
        for k in labels
            a=b7[k];b=c16[k]
            @printf(io,"%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%s\n",k,a...,b...,norm(b-a),FRAME)
        end
    end
    qa=joinpath(out,"geometry_QA.csv")
    open(qa,"w") do io
        println(io,"variant,channel_count,min_pair_distance_mm,closest_pair,pairs_below_23mm,mean_mirror_gap_mm,anatomical_status")
        for (name,pos) in (("B7",b7),("C16",c16))
            s=summary(pos,labels)
            @printf(io,"%s,%d,%.5f,%s,%d,%.5f,EXPERIMENTAL_UNVERIFIED\n",
                name,length(labels),s.min,s.closest,length(s.close),s.symmetry)
        end
    end
    pairsfile=joinpath(out,"close_pairs_diagnostic.csv")
    open(pairsfile,"w") do io
        println(io,"variant,channel_a,channel_b,straight_line_mm,threshold_mm")
        for (name,pos) in (("B7",b7),("C16",c16)), (a,b,dist) in summary(pos,labels).close
            @printf(io,"%s,%s,%s,%.5f,%.1f\n",name,a,b,dist,CLOSE_GAP_MM)
        end
    end
    # Standard-library TOML makes metadata independently machine readable in Julia.
    manifest=Dict{String,Any}(
        "format_version"=>"1.0",
        "coordinate_frame"=>FRAME,
        "units"=>"mm",
        "orientation"=>"registered head coordinate frame: +Y front; +Z up; -X anatomical left (assumed)",
        "channel_count"=>length(labels),
        "channel_labels"=>labels,
        "recommended_selection"=>"NONE - select B7 or C16 explicitly",
        "anatomical_validation"=>"NOT_PERFORMED",
        "interpretation"=>"B7 is a geometric baseline. C16 is a deformation conditioned on provisional C15 landmarks; NOT independently verified 10-10 anatomy.",
        "distance_metric"=>"Euclidean 3D, not scalp geodesic; threshold exploratory",
        "landmark_provenance"=>landmark_status,
        "inputs"=>Dict("B7"=>"phaseB7_all28_candidates.csv",
                        "C16"=>"phaseC16_EXPERIMENTAL_landmark_conditioned_28.csv",
                        "landmarks"=>"phaseC15_PROVISIONAL_landmark_strategy.csv",
                        "head"=>"head_model/realistic_head.stl",
                        "transform"=>"registration_scalp_refined.toml"),
        "exports"=>Dict("B7"=>basename(b7path),"C16"=>basename(c16path),
                        "comparison"=>basename(comparison),"geometry_QA"=>basename(qa),
                        "close_pairs"=>basename(pairsfile))
    )
    manifestpath=joinpath(out,"montage_manifest.toml")
    open(manifestpath,"w") do io
        TOML.print(io,manifest)
    end
    # Hashing input source files helps identify changes between runs.
    provenance=joinpath(out,"input_checksums_sha256.txt")
    open(provenance,"w") do io
        for f in ("phaseB7_all28_candidates.csv","phaseC16_EXPERIMENTAL_landmark_conditioned_28.csv",
                  "phaseC15_PROVISIONAL_landmark_strategy.csv","registration_scalp_refined.toml")
            p=joinpath(ROOT,f)
            println(io,bytes2hex(sha256(read(p))),"  ",f)
        end
    end
    return out
end

function read_landmark_status(path)
    arr,h=read_csv(path)
    for c in ("label","anatomical_status","coordinate_frame","independent")
        haskey(h,c) || error("C15 file missing column: $c")
    end
    d=Dict{String,String}()
    for i in axes(arr,1)
        lab=uppercase(strip(string(arr[i,h["label"]])))
        lab in ("NAS","LPA","RPA","INI") || continue
        strip(string(arr[i,h["coordinate_frame"]]))==FRAME || error("C15 frame mismatch for $lab")
        lowercase(strip(string(arr[i,h["independent"]])))=="false" || error("Unexpected independent=true at $lab")
        d[lab]=strip(string(arr[i,h["anatomical_status"]]))
    end
    length(d)==4 || error("Expected four provisional landmark rows; found $(length(d))")
    return d
end

function render(P,F,b7,c16,labels)
    GLMakie.activate!(inline=false)
    fig=Figure(size=(1460,950),backgroundcolor=:white)
    ax=Axis3(fig[1,1],aspect=:data,azimuth=pi/4,elevation=.28,
        title="Phase C18 | 28-channel experimental scalp montages")
    m=GeometryBasics.Mesh([Point3f(P[:,i]...) for i in axes(P,2)],
        [GeometryBasics.TriangleFace{Int32}(t...) for t in F])
    mesh!(ax,m,color=RGBf(.72,.77,.82),shading=true)
    hidedecorations!(ax);hidespines!(ax)
    mode=Observable(3)  # 1 B7, 2 C16, 3 comparison
    showlabels=Observable(false)
    showpairs=Observable(false)
    b7pts=[Point3f(b7[k]...) for k in labels]
    c16pts=[Point3f(c16[k]...) for k in labels]
    showb7=lift(m->m==1 || m==3,mode)
    showc16=lift(m->m==2 || m==3,mode)
    scatter!(ax,b7pts,color=:dodgerblue,markersize=13,visible=showb7)
    scatter!(ax,c16pts,color=:orange,markersize=19,strokecolor=:black,strokewidth=.4,visible=showc16)
    txt_b7=lift((l,v)->l&&v,showlabels,showb7)
    txt_c16=lift((l,v)->l&&v,showlabels,showc16)
    text!(ax,b7pts,text=labels,color=:dodgerblue,fontsize=12,visible=txt_b7)
    text!(ax,c16pts,text=labels,color=:black,fontsize=12,visible=txt_c16)
    for (name,pos,enabled) in (("B7",b7,showb7),("C16",c16,showc16))
        segments=Point3f[]
        for (a,b,_) in summary(pos,labels).close
            push!(segments,Point3f(pos[a]...));push!(segments,Point3f(pos[b]...))
        end
        if !isempty(segments)
            visible=lift((p,v)->p&&v,showpairs,enabled)
            linesegments!(ax,segments,color=:red,linewidth=3,visible=visible)
        end
    end
    ctrl=fig[2,1]=GridLayout()
    cams=(("Front",pi/2,.12),("Side",0.,.15),("Back",-pi/2,.12),
          ("Top",pi/2,pi/2-.03),("Three-quarter",pi/4,.28))
    for (j,(name,az,el)) in enumerate(cams)
        btn=Button(fig,label=name);ctrl[1,j]=btn
        on(btn.clicks) do _
            ax.azimuth[]=az;ax.elevation[]=el
        end
    end
    for (j,(name,value)) in enumerate((("B7",1),("C16",2),("Overlay",3)))
        btn=Button(fig,label=name);ctrl[1,j+5]=btn
        on(btn.clicks) do _
            mode[]=value
        end
    end
    for (j,(name,state)) in enumerate((("Toggle labels",showlabels),("Toggle close pairs",showpairs)))
        btn=Button(fig,label=name);ctrl[1,j+8]=btn
        on(btn.clicks) do _
            state[]=!state[]
        end
    end
    Label(fig[3,1],"Blue: B7 geometry baseline | Orange: C16 landmark-conditioned experiment | Red: close-pair diagnostics | Anatomical 10-10 validation not established",fontsize=13)
    display(fig)
    ACTIVE_VIEW[]=fig
    println("GLMakie display requested.")
end

function run()
    println("\n=== PHASE C18: FINAL EXPERIMENTAL MONTAGE VIEWER AND EXPORT ===")
    for rel in ("phaseB7_all28_candidates.csv",
                "phaseC16_EXPERIMENTAL_landmark_conditioned_28.csv",
                "phaseC15_PROVISIONAL_landmark_strategy.csv",
                "registration_scalp_refined.toml","head_model/realistic_head.stl",
                "bem/electrodes_mapped.csv")
        isfile(joinpath(ROOT,rel)) || error("Required input missing: $rel")
    end
    b7=read_positions(joinpath(ROOT,"phaseB7_all28_candidates.csv"))
    c16=read_positions(joinpath(ROOT,"phaseC16_EXPERIMENTAL_landmark_conditioned_28.csv"))
    labels=sort!(collect(target_labels()))
    length(labels)==28 || error("Expected exactly 28 target channel labels, got $(length(labels))")
    all(haskey(b7,k) && haskey(c16,k) for k in labels) || error("Missing target label in B7 or C16")
    for k in labels
        all(isfinite,b7[k]) && all(isfinite,c16[k]) || error("Non-finite channel coordinate $k")
    end
    landmarks=read_landmark_status(joinpath(ROOT,"phaseC15_PROVISIONAL_landmark_strategy.csv"))
    shifts=[norm(c16[k]-b7[k]) for k in labels]
    for (name,pos) in (("B7",b7),("C16",c16))
        s=summary(pos,labels)
        @printf("%s: %d channels | min pair %.2f mm (%s) | close pairs %d | mirror mean %.2f mm\n",
            name,length(labels),s.min,s.closest,length(s.close),s.symmetry)
    end
    @printf("B7 to C16 median/max displacement: %.2f / %.2f mm\n",median(shifts),maximum(shifts))
    out=export_files(b7,c16,labels,landmarks)
    println("Exports saved to: ",out)
    println("C16 is NOT selected as anatomically better than B7; both exported independently.")
    println("Loading registered head mesh for interactive view ...")
    P,F=registered_mesh()
    render(P,F,b7,c16,labels)
    nothing
end
end # module
Base.invokelatest(PhaseC18FinalIntegration.run)
