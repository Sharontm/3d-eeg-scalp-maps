module PhaseC16LandmarkConditionedMontage
using FileIO, MeshIO, GeometryBasics, GLMakie
using TOML, DelimitedFiles, Statistics, LinearAlgebra, Printf, NearestNeighbors
const ROOT = @__DIR__
const ACTIVE_VIEW = Ref{Any}(nothing)
const FRAME = "registered_realistic_stl_mm"
# Explicit deformation parameters; no parameters are fitted to EEG anatomical truth.
const FIELD_SIGMA_MM = 75.0
const FIELD_REGULARIZER = 1.2
const FIELD_GAIN = 0.65
const MAX_PRE_SNAP_SHIFT_MM = 15.0
const SCALP_Z_FLOOR_MM = -25.0
const CLOSE_GAP_MM = 23.0 # exploratory screen, not an EEG placement standard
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

function c15_landmarks(path)
    arr,h=read_csv(path)
    required=("label","x_mm","y_mm","z_mm","coordinate_frame","anatomical_status","independent","quality_flags")
    all(haskey(h,k) for k in required) || error("C15 landmark file lacks required fields")
    coords=Dict{String,Vector{Float64}}();flags=Dict{String,String}()
    for i in axes(arr,1)
        k=uppercase(strip(string(arr[i,h["label"]])))
        k in ("NAS","LPA","RPA","INI") || continue
        strip(string(arr[i,h["coordinate_frame"]]))==FRAME || error("C15 $k frame differs from expected $FRAME")
        lowercase(strip(string(arr[i,h["independent"]])))=="false" || error("C15 $k unexpectedly marked independent")
        occursin("UNVERIFIED",uppercase(strip(string(arr[i,h["anatomical_status"]])))) || error("C15 $k unverified status expected")
        haskey(coords,k) && error("Repeated C15 $k")
        coords[k]=[number(arr[i,h[q]]) for q in ("x_mm","y_mm","z_mm")]
        flags[k]=strip(string(arr[i,h["quality_flags"]]))
    end
    all(haskey(coords,k) for k in ("NAS","LPA","RPA","INI")) || error("C15 missing landmarks")
    coords,flags
end
function phaseA_references(path)
    arr,h=read_csv(path)
    all(haskey(h,k) for k in ("label","provided_x_mm","provided_y_mm","provided_z_mm")) || error("Phase A file missing reference coordinates")
    d=Dict{String,Vector{Float64}}()
    for i in axes(arr,1)
        k=uppercase(strip(string(arr[i,h["label"]])))
        k in ("NAS","LPA","RPA") || continue
        p=try [number(arr[i,h[q]]) for q in ("provided_x_mm","provided_y_mm","provided_z_mm")] catch; continue end
        all(isfinite,p) && (d[k]=p)
    end
    all(haskey(d,k) for k in ("NAS","LPA","RPA")) || error("Need all three Phase A NAS/LPA/RPA reference points (provenance unverified)")
    d
end
# Smooth, bounded *experimental* displacement field. Independent landmarks are absent,
# hence no part of this field is asserted to be anatomically correct.
function deformation(p,ref,new,cz)
    numerator=zeros(3)
    denom=FIELD_REGULARIZER
    for k in ("NAS","LPA","RPA")
        w=exp(-sum(abs2,p-ref[k])/(2*FIELD_SIGMA_MM^2))
        numerator .+= w .* (new[k]-ref[k])
        denom+=w
    end
    # Keep the existing Cz region near the B7 anchor; damp the field locally.
    denom+=2.0*exp(-sum(abs2,p-cz)/(2*37.0^2))
    v=FIELD_GAIN .* numerator ./ denom
    mag=norm(v)
    mag>MAX_PRE_SNAP_SHIFT_MM && (v .*= MAX_PRE_SNAP_SHIFT_MM/mag)
    v
end
function allpairs(positions,labels)
    pairs=Tuple{String,String,Float64}[]
    for i in 1:(length(labels)-1), j in (i+1):length(labels)
        push!(pairs,(labels[i],labels[j],norm(positions[labels[i]]-positions[labels[j]])))
    end
    sort!(pairs,by=t->t[3]);pairs
end
function show_view(P,F,b7,new,labels,lm,ref,closepairs)
    GLMakie.activate!(inline=false)
    fig=Figure(size=(1460,950),backgroundcolor=:white)
    ax=Axis3(fig[1,1],aspect=:data,azimuth=pi/4,elevation=.28,
        title="C16 | Landmark-conditioned experimental montage vs B7 (UNVERIFIED)")
    geom=GeometryBasics.Mesh([Point3f(P[:,i]...) for i in axes(P,2)],
        [GeometryBasics.TriangleFace{Int32}(f...) for f in F])
    mesh!(ax,geom,color=RGBf(.72,.77,.82),shading=true)
    hidedecorations!(ax);hidespines!(ax)
    b7pts=[Point3f(b7[k]...) for k in labels]
    newpts=[Point3f(new[k]...) for k in labels]
    showold=Observable(true);showlabels=Observable(true);showlinks=Observable(true)
    scatter!(ax,b7pts,color=:dodgerblue,markersize=13,visible=showold)
    scatter!(ax,newpts,color=:orange,markersize=22,strokecolor=:black,strokewidth=0.5)
    oldtxt=text!(ax,b7pts,text=labels,color=:dodgerblue,fontsize=11,visible=lift((a,b)->a&&b,showold,showlabels))
    newtxt=text!(ax,newpts,text=labels,color=:black,fontsize=14,visible=showlabels)
    lines=Point3f[]
    for k in labels
        push!(lines,Point3f(b7[k]...));push!(lines,Point3f(new[k]...))
    end
    linesegments!(ax,lines,color=:purple,linewidth=2,visible=showlinks)
    nearpts=Point3f[]
    for (a,b,_) in closepairs
        push!(nearpts,Point3f(new[a]...));push!(nearpts,Point3f(new[b]...))
    end
    showclose=Observable(true)
    if !isempty(nearpts)
        linesegments!(ax,nearpts,color=:red,linewidth=4,visible=showclose)
    end
    landmarks=[Point3f(lm[k]...) for k in ("NAS","LPA","RPA","INI")]
    scatter!(ax,landmarks,color=:green3,markersize=27,marker=:diamond)
    landmarklabels=text!(ax,landmarks,text=[k*"?" for k in ("NAS","LPA","RPA","INI")],
        color=:darkgreen,fontsize=14,visible=showlabels)
    ctrl=fig[2,1]=GridLayout()
    for (j,(name,az,el)) in enumerate((("Front",pi/2,.12),("Side",0.,.15),
        ("Back",-pi/2,.12),("Top",pi/2,pi/2-.03),("Three-quarter",pi/4,.28)))
        btn=Button(fig,label=name);ctrl[1,j]=btn
        on(btn.clicks) do _
            ax.azimuth[]=az;ax.elevation[]=el
        end
    end
    for (j,label,flag) in ((6,"Toggle B7",showold),(7,"Toggle labels",showlabels),
                           (8,"Toggle shifts",showlinks),(9,"Toggle close pairs",showclose))
        btn=Button(fig,label=label);ctrl[1,j]=btn
        on(btn.clicks) do _;flag[]=!flag[];end
    end
    Label(fig[3,1],"Blue=B7 | Orange=C16 | Green=provisional landmarks | Purple=shift | Red=close pairs | Clinical 10-10 accuracy NOT established",fontsize=14)
    display(fig)
    ACTIVE_VIEW[]=fig
    println("GLMakie display requested.")
end
function run()
    println("\n=== PHASE C16: LANDMARK-CONDITIONED 28-CHANNEL EXPERIMENTAL RECONSTRUCTION ===")
    for f in ("phaseB7_all28_candidates.csv","phaseC15_PROVISIONAL_landmark_strategy.csv",
              "phaseA_landmark_audit.csv","registration_scalp_refined.toml")
        isfile(joinpath(ROOT,f)) || error("Missing input: $f")
    end
    isfile(joinpath(ROOT,"head_model","realistic_head.stl")) || error("Missing realistic head STL")
    b7=read_positions(joinpath(ROOT,"phaseB7_all28_candidates.csv"))
    labels=sort(collect(target_labels()))
    length(labels)==28 || error("Expected 28 target labels; got $(length(labels))")
    all(haskey(b7,k) for k in labels) || error("B7 file missing target electrodes")
    lm,flags=c15_landmarks(joinpath(ROOT,"phaseC15_PROVISIONAL_landmark_strategy.csv"))
    refs=phaseA_references(joinpath(ROOT,"phaseA_landmark_audit.csv"))
    println("Inputs: B7=28; C15=4 unverified candidates; PhaseA=3 transferred unverified anchors")
    println("INI is NOT used in the deformation because no corresponding verified/template anchor exists.")
    for k in ("NAS","LPA","RPA")
        @printf("  %-3s reference->C15 shift %6.2f mm (unverified)\n",k,norm(lm[k]-refs[k]))
    end
    P,F=registered_mesh()
    G=surface_graph(P,F,zfloor=SCALP_Z_FLOOR_MM)
    valid=[i for i in axes(P,2) if P[3,i]>SCALP_Z_FLOOR_MM && !isempty(G[i])]
    isempty(valid) && error("Empty working scalp graph")
    t0=KDTree(P[:,valid]);seedidx,seedgap=nn(t0,b7["CZ"])
    comp=component(G,valid[seedidx]);tree=KDTree(P[:,comp])
    @printf("Connected scalp: %d / %d simplified vertices; original Cz gap %.2f mm\n",length(comp),size(P,2),seedgap)
    # Bilateral displacement is derived solely from unverified landmark differences.
    # After deformation use nearest point in the scalp component (voxel mesh vertices).
    # This introduces discretization error and is explicitly quantified in CSV.
    out=Dict{String,Vector{Float64}}()
    diag=Dict{String,Tuple{Float64,Float64,Float64,Float64}}()
    for k in labels
        old=b7[k]
        if k=="CZ"
            out[k]=copy(old) # Keep the existing Cz anchor exactly unchanged.
            diag[k]=(0.0,0.0,0.0,0.0)
            continue
        end
        shift=deformation(old,refs,lm,b7["CZ"])
        trial=old+shift
        idx,snapgap=nn(tree,trial)
        candidate=Vector{Float64}(P[:,comp[idx]])
        out[k]=candidate
        diag[k]=(norm(shift),snapgap,norm(candidate-old),norm(candidate-trial))
    end
    baselinepairs=allpairs(b7,labels)
    candidatepairs=allpairs(out,labels)
    closepairs=[p for p in candidatepairs if p[3]<CLOSE_GAP_MM]
    oldclose=[p for p in baselinepairs if p[3]<CLOSE_GAP_MM]
    shifts=[diag[k][3] for k in labels]
    @printf("Baseline minimum spacing: %.2f mm (%s/%s), pairs < %.0f mm: %d\n",baselinepairs[1][3],baselinepairs[1][1],baselinepairs[1][2],CLOSE_GAP_MM,length(oldclose))
    @printf("C16 minimum spacing: %.2f mm (%s/%s), pairs < %.0f mm: %d\n",candidatepairs[1][3],candidatepairs[1][1],candidatepairs[1][2],CLOSE_GAP_MM,length(closepairs))
    @printf("C16 median/max movement from B7: %.2f / %.2f mm\n",median(shifts),maximum(shifts))
    @printf("C16 nearest connected-graph vertex snap median/max: %.2f / %.2f mm\n",median([diag[k][2] for k in labels]),maximum([diag[k][2] for k in labels]))
    for (a,b,d) in closepairs
        @printf("  close: %-4s %-4s %6.2f mm\n",a,b,d)
    end
    outcsv=joinpath(ROOT,"phaseC16_EXPERIMENTAL_landmark_conditioned_28.csv")
    open(outcsv,"w") do io
        println(io,"label,x_mm,y_mm,z_mm,coordinate_frame,source,anatomical_status,independent,baseline_x_mm,baseline_y_mm,baseline_z_mm,pre_snap_field_magnitude_mm,snap_gap_mm,total_shift_from_B7_mm,quality_flags")
        for k in labels
            p=out[k];o=b7[k];raw,snap,move,_=diag[k]
            @printf(io,"%s,%.5f,%.5f,%.5f,%s,PHASEC16_SMOOTH_LANDMARK_CONDITIONED_B7,PROVISIONAL_UNVERIFIED,false,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%s\n",
                k,p...,FRAME,o...,raw,snap,move,"C15_LANDMARKS_UNVERIFIED;NOT_STANDARD_10_10_CONSTRUCTION")
        end
    end
    summaryfile=joinpath(ROOT,"phaseC16_reconstruction_audit.txt")
    open(summaryfile,"w") do io
        println(io,"PHASE C16 EXPERIMENTAL RECONSTRUCTION AUDIT")
        println(io,"Algorithm: regularized Gaussian kernel displacement of existing B7 sites; snap to voxelized connected scalp graph")
        println(io,"This is NOT a fresh independent 10-10 reconstruction, and NOT an anatomical-validation result.")
        println(io,"Unverified Phase A reference anchors + unverified C15 targets supply displacement. INI is excluded from field.")
        println(io,"Field sigma mm=$FIELD_SIGMA_MM, regularizer=$FIELD_REGULARIZER, gain=$FIELD_GAIN, cap mm=$MAX_PRE_SNAP_SHIFT_MM")
        println(io,"Mesh and landmark frame=$FRAME, current registration is head-specific")
        println(io,"Baseline min gap=$(baselinepairs[1]); close count=$(length(oldclose))")
        println(io,"Experimental min gap=$(candidatepairs[1]); close count=$(length(closepairs))")
        println(io,"Movement median=$(median(shifts)) mm; maximum=$(maximum(shifts)) mm")
        println(io,"C15 landmark quality flags:")
        for k in ("NAS","LPA","RPA","INI")
            println(io,"  $k: $(flags[k])")
        end
        println(io,"Coordinates are vertex-snapped on voxel clustered scalp, not closest points on original triangles.")
        println(io,"No geometrical quality metric implies anatomical accuracy. Original B7 unchanged.")
    end
    println("Saved: ",outcsv)
    println("Saved: ",summaryfile)
    println("This is an experimental B7 deformation, NOT a validated anatomical 10-10 reconstruction.")
    show_view(P,F,b7,out,labels,lm,refs,closepairs)
    nothing
end
end
Base.invokelatest(PhaseC16LandmarkConditionedMontage.run)
