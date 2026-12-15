module PhaseC17FinalGeometryRobustness
using FileIO, MeshIO, GeometryBasics, GLMakie
using TOML, DelimitedFiles, Statistics, LinearAlgebra, Printf, NearestNeighbors
const ROOT = @__DIR__
const ACTIVE_VIEW = Ref{Any}(nothing)
const FRAME = "registered_realistic_stl_mm"
const FIELD_SIGMA_MM = 75.0
const FIELD_REGULARIZER = 1.2
const FIELD_GAIN = 0.65
const MAX_PRE_SNAP_SHIFT_MM = 15.0
const SCALP_Z_FLOOR_MM = -25.0
const CLOSE_GAP_MM = 23.0 # diagnostic threshold, not EEG standard
const PERTURBATION_MM = 3.0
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

function reconstruct(b7,refs,lm,labels,P,comp,tree)
    out=Dict{String,Vector{Float64}}()
    trialgaps=Dict{String,Float64}()
    for k in labels
        old=b7[k]
        if k=="CZ"
            out[k]=copy(old)
            trialgaps[k]=0.0
        else
            trial=old+deformation(old,refs,lm,b7["CZ"])
            idx,gap=nn(tree,trial)
            out[k]=Vector{Float64}(P[:,comp[idx]])
            trialgaps[k]=gap
        end
    end
    out,trialgaps
end

function summarize(pos,labels)
    ps=allpairs(pos,labels)
    (min_dist=ps[1][3],min_pair=ps[1][1]*"/"*ps[1][2],
     close_count=count(p->p[3]<CLOSE_GAP_MM,ps),
     mirror=mirror_summary(pos),pairs=ps)
end

function make_view(P,F,b7,c16,labels,landmarks,worst,channelshifts)
    GLMakie.activate!(inline=false)
    fig=Figure(size=(1460,950),backgroundcolor=:white)
    ax=Axis3(fig[1,1],aspect=:data,azimuth=pi/4,elevation=.28,
        title="C17 | B7 and C16 with ±3 mm landmark sensitivity (UNVERIFIED)")
    geom=GeometryBasics.Mesh([Point3f(P[:,i]...) for i in axes(P,2)],
        [GeometryBasics.TriangleFace{Int32}(f...) for f in F])
    mesh!(ax,geom,color=RGBf(.72,.77,.82),shading=true)
    hidedecorations!(ax);hidespines!(ax)
    oldpts=[Point3f(b7[k]...) for k in labels]
    newpts=[Point3f(c16[k]...) for k in labels]
    worstpts=[Point3f(worst[k]...) for k in labels]
    showbase=Observable(true);showsens=Observable(true);showlabels=Observable(false)
    scatter!(ax,oldpts,color=:dodgerblue,markersize=13,visible=showbase)
    scatter!(ax,newpts,color=:orange,markersize=21,strokecolor=:black,strokewidth=.5)
    scatter!(ax,worstpts,color=:purple,markersize=13,marker=:diamond,visible=showsens)
    linepts=Point3f[]
    for k in labels
        push!(linepts,Point3f(c16[k]...));push!(linepts,Point3f(worst[k]...))
    end
    linesegments!(ax,linepts,color=:purple,linewidth=2,visible=showsens)
    text!(ax,newpts,text=labels,color=:black,fontsize=13,visible=showlabels)
    green=[Point3f(landmarks[k]...) for k in ("NAS","LPA","RPA","INI")]
    scatter!(ax,green,color=:green3,marker=:diamond,markersize=23)
    ctrl=fig[2,1]=GridLayout()
    for (j,(name,az,el)) in enumerate((("Front",pi/2,.12),("Side",0.,.15),
       ("Back",-pi/2,.12),("Top",pi/2,pi/2-.03),("Three-quarter",pi/4,.28)))
        btn=Button(fig,label=name);ctrl[1,j]=btn
        on(btn.clicks) do _
            ax.azimuth[]=az;ax.elevation[]=el
        end
    end
    for (j,name,state) in ((6,"Toggle B7",showbase),(7,"Toggle perturbation",showsens),
                            (8,"Toggle labels",showlabels))
        btn=Button(fig,label=name);ctrl[1,j]=btn
        on(btn.clicks) do _
            state[]=!state[]
        end
    end
    Label(fig[3,1],"Blue=B7 | Orange=C16 | Purple=most displaced per-channel perturbation result | Green=provisional landmarks",fontsize=14)
    display(fig)
    ACTIVE_VIEW[]=fig
    println("GLMakie display requested.")
end

function run()
    println("\n=== PHASE C17: GEOMETRY AND LANDMARK-PERTURBATION AUDIT ===")
    required=("phaseB7_all28_candidates.csv","phaseC16_EXPERIMENTAL_landmark_conditioned_28.csv",
        "phaseC15_PROVISIONAL_landmark_strategy.csv","phaseA_landmark_audit.csv",
        "registration_scalp_refined.toml")
    for f in required
        isfile(joinpath(ROOT,f)) || error("Missing input: $f")
    end
    b7=read_positions(joinpath(ROOT,"phaseB7_all28_candidates.csv"))
    existing=read_positions(joinpath(ROOT,"phaseC16_EXPERIMENTAL_landmark_conditioned_28.csv"))
    labels=sort(collect(target_labels()))
    length(labels)==28 || error("Expected 28 target channels, got $(length(labels))")
    all(haskey(b7,k) && haskey(existing,k) for k in labels) || error("B7/C16 missing a channel")
    lm,flags=c15_landmarks(joinpath(ROOT,"phaseC15_PROVISIONAL_landmark_strategy.csv"))
    refs=phaseA_references(joinpath(ROOT,"phaseA_landmark_audit.csv"))
    P,F=registered_mesh()
    G=surface_graph(P,F,zfloor=SCALP_Z_FLOOR_MM)
    valid=[i for i in axes(P,2) if P[3,i]>SCALP_Z_FLOOR_MM && !isempty(G[i])]
    isempty(valid) && error("Working graph has no valid vertices")
    t0=KDTree(P[:,valid]);seed,_=nn(t0,b7["CZ"])
    comp=component(G,valid[seed]);tree=KDTree(P[:,comp])
    @printf("Connected scalp: %d / %d vertices\n",length(comp),size(P,2))
    original,snapgaps=reconstruct(b7,refs,lm,labels,P,comp,tree)
    mismatch=[norm(original[k]-existing[k]) for k in labels]
    @printf("C16 reproduction max coordinate difference: %.5f mm\n",maximum(mismatch))
    maximum(mismatch)<=0.03 || error("C16 reconstruction mismatch! Check C16 parameters/scripts before interpreting C17")
    a=summarize(b7,labels);b=summarize(existing,labels)
    shifts=[norm(existing[k]-b7[k]) for k in labels]
    @printf("B7:  min %.2f mm (%s), %d close pairs, mirror mean %.2f mm\n",a.min_dist,a.min_pair,a.close_count,a.mirror)
    @printf("C16: min %.2f mm (%s), %d close pairs, mirror mean %.2f mm\n",b.min_dist,b.min_pair,b.close_count,b.mirror)
    @printf("B7→C16 shift median/max %.2f / %.2f mm\n",median(shifts),maximum(shifts))
    # Distances to the same working mesh's vertices; NOT to triangles or independent ground truth.
    b7vertex=[nn(tree,b7[k])[2] for k in labels]
    c16vertex=[nn(tree,existing[k])[2] for k in labels]
    @printf("Nearest connected vertex distance B7 median/max %.2f / %.2f mm\n",median(b7vertex),maximum(b7vertex))
    @printf("Nearest connected vertex distance C16 median/max %.2f / %.2f mm\n",median(c16vertex),maximum(c16vertex))
    scenariofile=joinpath(ROOT,"phaseC17_perturbation_scenarios.csv")
    robustness=Dict(k=>Float64[] for k in labels)
    maxshifts=Dict(k=>0.0 for k in labels)
    worst=Dict(k=>copy(existing[k]) for k in labels)
    scenariomins=Float64[];scenariocloses=Int[]
    openscenarios=open(scenariofile,"w")
    println(openscenarios,"anchor,coordinate,perturbation_mm,min_pair_distance_mm,min_pair,close_pair_count,mean_pair_mirror_mm,median_channel_shift_from_C16_mm,max_channel_shift_from_C16_mm")
    for anchor in ("NAS","LPA","RPA"), dim in 1:3, delta in (-PERTURBATION_MM,PERTURBATION_MM)
        changed=Dict(k=>copy(lm[k]) for k in Base.keys(lm))
        changed[anchor][dim]+=delta
        trial,_=reconstruct(b7,refs,changed,labels,P,comp,tree)
        score=summarize(trial,labels)
        scenario_shift=[norm(trial[k]-existing[k]) for k in labels]
        push!(scenariomins,score.min_dist);push!(scenariocloses,score.close_count)
        for (i,k) in enumerate(labels)
            push!(robustness[k],scenario_shift[i])
            if scenario_shift[i]>maxshifts[k]
                maxshifts[k]=scenario_shift[i]
                worst[k]=copy(trial[k])
            end
        end
        @printf(openscenarios,"%s,%s,%.2f,%.5f,%s,%d,%.5f,%.5f,%.5f\n",
            anchor,("X","Y","Z")[dim],delta,score.min_dist,score.min_pair,
            score.close_count,score.mirror,median(scenario_shift),maximum(scenario_shift))
    end
    close(openscenarios)
    @printf("Perturbations tested: %d (one C15 anchor coordinate ±%.1f mm at a time)\n",length(scenariomins),PERTURBATION_MM)
    @printf("Perturbed min spacing range: %.2f to %.2f mm; close pair count range: %d to %d\n",
        minimum(scenariomins),maximum(scenariomins),minimum(scenariocloses),maximum(scenariocloses))
    @printf("Largest individual channel shift from C16 under tested perturbations: %.2f mm\n",maximum(values(maxshifts)))
    perchannel=joinpath(ROOT,"phaseC17_per_channel_geometry_and_robustness.csv")
    closemap=Dict(k=>0 for k in labels)
    for (u,v,_) in b.pairs
        if norm(existing[u]-existing[v])<CLOSE_GAP_MM
            closemap[u]+=1;closemap[v]+=1
        end
    end
    open(perchannel,"w") do io
        println(io,"label,b7_x_mm,b7_y_mm,b7_z_mm,c16_x_mm,c16_y_mm,c16_z_mm,shift_from_B7_mm,b7_nearest_working_vertex_mm,c16_nearest_working_vertex_mm,closest_C16_neighbor,closest_C16_neighbor_mm,c16_close_pair_count,perturb_median_shift_mm,perturb_max_shift_mm,coordinate_frame,anatomical_status")
        for (i,k) in enumerate(labels)
            neigh=sort([(norm(existing[k]-existing[j]),j) for j in labels if j!=k],by=first)[1]
            @printf(io,"%s,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%s,%.5f,%d,%.5f,%.5f,%s,PROVISIONAL_UNVERIFIED\n",
                k,b7[k]...,existing[k]...,shifts[i],b7vertex[i],c16vertex[i],neigh[2],neigh[1],closemap[k],
                median(robustness[k]),maxshifts[k],FRAME)
        end
    end
    summaryfile=joinpath(ROOT,"phaseC17_final_geometry_robustness_report.txt")
    open(summaryfile,"w") do io
        println(io,"PHASE C17 — FINAL EXPERIMENTAL GEOMETRY AND ROBUSTNESS AUDIT")
        println(io,"Frame: $FRAME")
        println(io,"B7 and C16 target channels: 28")
        println(io,"C16 self-reproduction maximum coordinate discrepancy: $(maximum(mismatch)) mm")
        println(io,"B7 minimum spacing: $(a.min_dist) mm; $(a.min_pair); close pairs <23mm: $(a.close_count)")
        println(io,"C16 minimum spacing: $(b.min_dist) mm; $(b.min_pair); close pairs <23mm: $(b.close_count)")
        println(io,"Mean mirror gap: B7=$(a.mirror) mm; C16=$(b.mirror) mm")
        println(io,"Median/max C16 displacement from B7: $(median(shifts))/$(maximum(shifts)) mm")
        println(io,"Nearest-vertex B7 median/max: $(median(b7vertex))/$(maximum(b7vertex)) mm")
        println(io,"Nearest-vertex C16 median/max: $(median(c16vertex))/$(maximum(c16vertex)) mm")
        println(io,"Landmark perturbation scenarios: $(length(scenariomins)) with exactly one anchor coordinate ±$PERTURBATION_MM mm per scenario")
        println(io,"Perturbed minimum spacing: $(minimum(scenariomins)) to $(maximum(scenariomins)) mm")
        println(io,"Perturbed close pairs count: $(minimum(scenariocloses)) to $(maximum(scenariocloses))")
        println(io,"Max channel shift from C16 under perturbation: $(maximum(values(maxshifts))) mm")
        println(io,"Landmarks NAS/LPA/RPA supplied by C15, unverified; INI excluded from deformation")
        println(io,"Close pair cutoff is exploratory, NOT standard 10-10 electrode spacing")
        println(io,"Voxel-mesh vertex proximity is not exact STL triangle distance; CAD geometry has no independent anatomical ground truth")
        println(io,"Perturbation robustness is NOT head-shape generalization or localization error")
        println(io,"B7 and C16 remain alternatives; nothing automatically selected or overwritten")
        println(io,"C15 flags:")
        for k in ("NAS","LPA","RPA","INI");println(io,"  $k: $(flags[k])");end
    end
    println("Saved: ",perchannel)
    println("Saved: ",scenariofile)
    println("Saved: ",summaryfile)
    println("Experimental geometry and sensitivity ONLY; no independent anatomical validation.")
    make_view(P,F,b7,existing,labels,lm,worst,maxshifts)
    nothing
end
end
Base.invokelatest(PhaseC17FinalGeometryRobustness.run)
