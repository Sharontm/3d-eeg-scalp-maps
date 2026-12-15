module Stage21AllChannels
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

# Source and target are in the SAME MRI coordinate frame, after registration.
# The head bounds are estimated from upper-scalp vertices. The spatial query
# transfers each template site to a location scaled to the target head bounds,
# then projects it onto TARGET scalp geometry. No target electrode data used.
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
function bounds(P)
    lo=vec(minimum(P,dims=2));hi=vec(maximum(P,dims=2))
    center=(lo+hi)./2
    span=(hi-lo)./2
    any(span.<5.) && error("Invalid scalp bounds")
    center,span
end

function calculate_all(ref,sourceP,targetP,targetids)
    # Subset fsaverage to upper scalp to avoid neck distorting the box.
    sourceids=[i for i in axes(sourceP,2) if sourceP[3,i]>=-25.0]
    length(sourceids)>=500 || error("Template scalp z-range unexpected")
    cs,rs=bounds(sourceP[:,sourceids])
    ct,rt=bounds(targetP[:,targetids])
    println("Template bounds center $(round.(cs,digits=1)); half-ranges $(round.(rs,digits=1))")
    println("Target bounds   center $(round.(ct,digits=1)); half-ranges $(round.(rt,digits=1))")
    # Scaled target scalp nearest neighbour: every channel has its own output
    # inferred from head dimensions and target surface, not from Stage19 points.
    tree=KDTree(targetP[:,targetids])
    out=Dict{String,Vector{Float64}}()
    pre=Dict{String,Vector{Float64}}()
    gaps=Dict{String,Float64}()
    for (k,p) in ref
        normalized=(p.-cs)./rs
        query=ct.+normalized.*rt
        j,d=nn(tree,query)
        out[k]=copy(targetP[:,targetids[j]])
        pre[k]=query
        gaps[k]=d
    end
    out,pre,gaps
end

function read_optional_positions(path)
    isfile(path) || return Dict{String,Vector{Float64}}()
    x,h=readdlm(path,',',Any,'\n';header=true)
    cols=Dict(strip(string(v))=>i for (i,v) in enumerate(vec(h)))
    all(haskey(cols,k) for k in ("label","x_mm","y_mm","z_mm")) || error("Expected label,x_mm,y_mm,z_mm in $path")
    positions=Dict{String,Vector{Float64}}()
    for i in axes(x,1)
        k=uppercase(strip(string(x[i,cols["label"]])))
        positions[k]=[Float64(x[i,cols[j]]) for j in ("x_mm","y_mm","z_mm")]
    end
    positions
end

function export_prediction(labels,pred,proposed,gaps,prior,truth,head)
    file=joinpath(ROOT,"stage21_predicted_all28.csv")
    open(file,"w") do io
        println(io,"label,x_mm,y_mm,z_mm,pre_projection_x_mm,pre_projection_y_mm,pre_projection_z_mm,projection_gap_mm,stage19_comparison_mm,independent_truth_error_mm,method,head")
        for k in labels
            p=pred[k];q=proposed[k]
            prev=haskey(prior,k) ? @sprintf("%.5f",norm(p-prior[k])) : ""
            gt=haskey(truth,k) ? @sprintf("%.5f",norm(p-truth[k])) : ""
            @printf(io,"%s,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%s,%s,%s,%s\n",k,p...,q...,gaps[k],prev,gt,"template_prior_plus_target_STL",basename(head))
        end
    end
    println("Saved: $file")
end

function viewer(P,F,labels,pred,prior,truth)
    GLMakie.activate!(inline=false)
    verts=[Point3f(P[1,i],P[2,i],P[3,i]) for i in axes(P,2)]
    surface=GeometryBasics.Mesh(verts,[GeometryBasics.TriangleFace{Int32}(f...) for f in F])
    fig=Figure(size=(1250,850),backgroundcolor=:white)
    ax=Axis3(fig[1,1],title="All-channel target-STL predictions | same camera for all layers",aspect=:data,azimuth=pi/2,elevation=0.15)
    mesh!(ax,surface,color=RGBf(.70,.75,.81),shading=true)
    hidedecorations!(ax);hidespines!(ax)
    p_pred=[Point3f(pred[k]...) for k in labels]
    p_prior=[Point3f(prior[k]...) for k in labels if haskey(prior,k)]
    tkeys=[k for k in labels if haskey(truth,k)]
    p_truth=[Point3f(truth[k]...) for k in tkeys]
    newplot=scatter!(ax,p_pred,color=:orange,markersize=17)
    oldplot=scatter!(ax,p_prior,color=(:dodgerblue,0.65),markersize=13)
    truthplot=scatter!(ax,p_truth,color=:limegreen,markersize=16)
    oldplot.visible[]=false
    truthplot.visible[]=false
    textplot=text!(ax,p_pred,text=labels,color=:black,fontsize=12,align=(:left,:bottom))
    controls=fig[2,1]=GridLayout()
    for (j,(title,az,el)) in enumerate((("Front",pi/2,0.15),("Side",0.,0.17),
                                        ("Back",-pi/2,0.15),("Top",pi/2,pi/2-0.03),
                                        ("Three-quarter",pi/4,0.3)))
        b=Button(fig,label=title); controls[1,j]=b
        on(b.clicks) do _
            ax.azimuth[]=az;ax.elevation[]=el
        end
    end
    toggle0=Button(fig,label="Toggle Stage19 blue"); controls[1,6]=toggle0
    on(toggle0.clicks) do _
        oldplot.visible[]=!oldplot.visible[]
    end
    toggle1=Button(fig,label="Toggle measured green"); controls[1,7]=toggle1
    on(toggle1.clicks) do _
        truthplot.visible[]=!truthplot.visible[]
    end
    toggle2=Button(fig,label="Toggle labels"); controls[1,8]=toggle2
    on(toggle2.clicks) do _
        textplot.visible[]=!textplot.visible[]
    end
    savebutton=Button(fig,label="Save PNG");controls[1,9]=savebutton
    on(savebutton.clicks) do _
        path=joinpath(ROOT,"stage21_all28_STL.png")
        save(path,fig)
        println("Saved screenshot: $path")
    end
    Label(fig[3,1],"Orange = newly calculated 28 sites | Blue = optional Stage19 comparison | Green = independent measurements (if supplied)",fontsize=14)
    display(GLMakie.Screen(),fig)
end

function run()
    println("\n=== ALL 28 EEG POSITIONS: GEOMETRY-CONDITIONED REFERENCE MAPPING ===")
    head=get(ENV,"STAGE21_HEAD",joinpath(ROOT,"head_model","realistic_head.stl"))
    reg=get(ENV,"STAGE21_REGISTRATION",joinpath(ROOT,"registration_scalp_refined.toml"))
    isfile(head) || error("Missing head: $head")
    isfile(reg) || error("Missing head-specific registration: $reg")
    if head!=joinpath(ROOT,"head_model","realistic_head.stl") && !haskey(ENV,"STAGE21_REGISTRATION")
        error("New heads REQUIRE their own explicit registration; do not reuse the original STL affine")
    end
    template=reference_montage(joinpath(ROOT,"bem","electrodes_mapped.csv"))
    source=read_obj_vertices(joinpath(ROOT,"bem","scalp_mesh.obj"))
    P,F=cluster_stl(FileIO.load(head),load_affine(reg);voxel=parse(Float64,get(ENV,"STAGE21_VOXEL_MM","2.5")))
    targetids=scalp_component(P,F)
    predicted,queries,gaps=calculate_all(template,source,P,targetids)
    labels=sort(collect(keys(predicted)))
    prior=read_optional_positions(joinpath(ROOT,"stage19_realistic_28_channels.csv"))
    truthfile=get(ENV,"STAGE21_TRUTH", head == joinpath(ROOT,"head_model","realistic_head.stl") ? joinpath(ROOT,"validation_electrodes.csv") : "")
    truth=isempty(truthfile) ? Dict{String,Vector{Float64}}() : read_optional_positions(truthfile)
    # Avoid presenting Stage19 comparisons for another subject/head.
    if head != joinpath(ROOT,"head_model","realistic_head.stl")
        prior=Dict{String,Vector{Float64}}()
    end
    dist=[gaps[k] for k in labels]
    @printf("Prediction-to-projection median/max gap: %.2f / %.2f mm (NOT localization accuracy)\n",median(dist),maximum(dist))
    shifts=[norm(predicted[k]-prior[k]) for k in labels if haskey(prior,k)]
    if !isempty(shifts)
        @printf("Difference from Stage19 (comparison ONLY): median/max %.2f / %.2f mm\n",median(shifts),maximum(shifts))
    end
    # Check gross left-right consistency and electrode collisions.
    wrong=String[]
    for k in labels
        m=match(r"(\d+)$",k)
        isnothing(m) && continue
        sign=isodd(parse(Int,m.captures[1])) ? -1 : 1
        sign*predicted[k][1]<=0 && push!(wrong,k)
    end
    minimum_gap=minimum(norm(predicted[a]-predicted[b]) for (i,a) in enumerate(labels) for b in labels[i+1:end])
    println("Left-right sign check: $(length(labels)-length(wrong)) / $(length(labels)) nominally OK; exceptions: $(isempty(wrong) ? "none" : join(wrong,", "))")
    @printf("Smallest pairwise Euclidean spacing %.2f mm\n",minimum_gap)
    errs=[norm(predicted[k]-truth[k]) for k in labels if haskey(truth,k)]
    if isempty(errs)
        println("ANATOMICAL VALIDATION: NOT PERFORMED. Supply independent validation_electrodes.csv for this head.")
    else
        @printf("Independent measured-electrode comparison (%d/%d channels): median/max %.2f / %.2f mm\n",length(errs),length(labels),median(errs),maximum(errs))
        println("Interpret as difference from provided digitization; verify registration, labels and measurement protocol.")
    end
    export_prediction(labels,predicted,queries,gaps,prior,truth,head)
    println("All channel outputs depend on the REFERENCE montage prior; this is NOT a landmark-free rule-based 10-20/10-10 derivation.")
    viewer(P,F,labels,predicted,prior,truth)
end
run()
end
