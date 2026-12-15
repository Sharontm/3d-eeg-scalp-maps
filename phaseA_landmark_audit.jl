module PhaseALandmarkAudit
using FileIO, MeshIO, GeometryBasics, GLMakie
using NearestNeighbors, TOML, Statistics, LinearAlgebra, Printf, DelimitedFiles
const ROOT = @__DIR__
# Keep a strong reference to the GLMakie window across REPL evaluations.
const ACTIVE_VIEW = Ref{Any}(nothing)

function affine(path)
    t=TOML.parsefile(path)
    r=t["affine_4x4_rows"]
    length(r)==4 && all(length(x)==4 for x in r) || error("Expected 4 affine_4x4_rows")
    A=[Float64(r[i][j]) for i=1:4,j=1:4]
    isapprox(A[4,:],[0.,0.,0.,1.];atol=1e-5) || error("Invalid 4x4 registration")
    A
end
function apply_affine(v,A)
    x,y,z=Float64(v[1]),Float64(v[2]),Float64(v[3])
    [A[1,1]*x+A[1,2]*y+A[1,3]*z+A[1,4],
     A[2,1]*x+A[2,2]*y+A[2,3]*z+A[2,4],
     A[3,1]*x+A[3,2]*y+A[3,3]*z+A[3,4]]
end

# Use GeometryBasics offset face indices directly. Voxel clustering reduces
# millions of STL coordinate entries but preserves nondegenerate face links.
function cluster_stl(mesh,A; voxel=2.5)
    raw=GeometryBasics.coordinates(mesh)
    faces=GeometryBasics.faces(mesh)
    lookup=Dict{NTuple{3,Int32},Int32}()
    sums=Vector{Vector{Float64}}(); counts=Int[]
    ix=Vector{Int32}(undef,length(raw))
    println("Clustering $(length(raw)) STL coordinate entries into $voxel mm voxels ...")
    for i in eachindex(raw)
        q=apply_affine(raw[i],A)
        key=(Int32(floor(q[1]/voxel)),Int32(floor(q[2]/voxel)),Int32(floor(q[3]/voxel)))
        j=get(lookup,key,Int32(0))
        if j==0
            push!(sums,q);push!(counts,1)
            j=Int32(length(sums));lookup[key]=j
        else
            sums[j].+=q;counts[j]+=1
        end
        ix[i]=j
    end
    P=hcat((sums[i]./counts[i] for i in eachindex(sums))...)
    F=NTuple{3,Int32}[];seen=Set{NTuple{3,Int32}}()
    for f in faces
        length(f)==3 || continue
        a,b,c=ix[f[1]],ix[f[2]],ix[f[3]]
        (a==b||b==c||a==c) && continue
        k=sort(Int32[a,b,c]);sig=(k[1],k[2],k[3])
        sig in seen && continue
        push!(seen,sig);push!(F,(a,b,c))
    end
    @printf("Simplified connected face representation: %d vertices; %d triangles\n",size(P,2),length(F))
    P,F
end

# Retained scalp component used in earlier stages: z floor and edge length.
# Important: this is a working-surface MASK, not an anatomically segmented scalp.
function working_component(P,F; floor=-25.,maxedge=11.)
    n=size(P,2);G=[Int[] for _ in 1:n]
    for (a0,b0,c0) in F
        a,b,c=Int(a0),Int(b0),Int(c0)
        for (u,v) in ((a,b),(b,c),(c,a))
            (P[3,u]>=floor && P[3,v]>=floor) || continue
            norm(P[:,u]-P[:,v])<=maxedge || continue
            push!(G[u],v);push!(G[v],u)
        end
    end
    eligible=[i for i in 1:n if P[3,i]>=floor && !isempty(G[i])]
    isempty(eligible) && error("Empty upper working surface; check registration coordinate system")
    seed=eligible[argmax(P[3,eligible])]
    seen=falses(n);seen[seed]=true
    queue=Int[seed];p=1
    while p<=length(queue)
        i=queue[p];p+=1
        for j in G[i]
            if !seen[j]
                seen[j]=true;push!(queue,j)
            end
        end
    end
    component=[i for i in eligible if seen[i]]
    @printf("Crown-connected working component: %d / %d simplified vertices\n",length(component),n)
    length(component)>1000 || error("Working component too small")
    component
end

be_i32(io)=Int(reinterpret(Int32,ntoh(read(io,UInt32))))
be_f32(io)=Float64(reinterpret(Float32,ntoh(read(io,UInt32))))
function reference_fif(path)
    d=Dict{String,Vector{Float64}}()
    open(path) do io
        while Base.position(io)+16 <= filesize(path)
            kind=be_i32(io); typ=be_i32(io); sz=be_i32(io); nxt=be_i32(io)
            0<=sz<=10000000 || error("Invalid FIF tag size")
            data=IOBuffer(read(io,sz))
            if kind==213 && typ==33 && sz==20
                kindpt=be_i32(data); ident=be_i32(data)
                xyz=[be_f32(data),be_f32(data),be_f32(data)].*1000
                if kindpt==1 && ident in (1,2,3)
                    d[Dict(1=>"LPA",2=>"NAS",3=>"RPA")[ident]]=xyz
                end
            end
            nxt==-1 && break
            nxt>0 && seek(io,nxt)
        end
    end
    all(haskey(d,k) for k in ("NAS","LPA","RPA")) || error("FIF lacks NAS/LPA/RPA")
    d
end
function target_csv(path)
    data,header=readdlm(path,',',Any,'\n';header=true)
    h=Dict(lowercase(strip(string(v)))=>i for (i,v) in enumerate(vec(header)))
    for field in ("label","x_mm","y_mm","z_mm")
        haskey(h,field) || error("Target landmarks CSV missing column $field")
    end
    d=Dict{String,Vector{Float64}}()
    for row in axes(data,1)
        lab=uppercase(strip(string(data[row,h["label"]])))
        lab in ("NAS","LPA","RPA","INI") || error("Unknown landmark label $lab")
        haskey(d,lab) && error("Duplicate landmark $lab")
        d[lab]=[data[row,h[c]] isa Number ? Float64(data[row,h[c]]) : parse(Float64,string(data[row,h[c]])) for c in ("x_mm","y_mm","z_mm")]
    end
    all(haskey(d,k) for k in ("NAS","LPA","RPA")) || error("Target landmark CSV must contain NAS, LPA and RPA")
    d
end

function posterior_proxy(P, fid)
    # Heuristic candidate, deliberately NOT identified as an anatomical inion.
    # Posterior direction is -Y under the current MRI-like registered axes.
    xmid=(fid["LPA"][1]+fid["RPA"][1])/2
    znas=fid["NAS"][3]
    inds=[i for i in axes(P,2) if abs(P[1,i]-xmid)<12 &&
          abs(P[3,i]-znas)<22 && P[2,i]<fid["NAS"][2]-50]
    isempty(inds) && return nothing
    idx=inds[argmin(P[2,inds])]
    P[:,idx]
end

function audit(P,F,fid; reference_only=true)
    alltree=KDTree(P)
    scalp_ids=working_component(P,F)
    scalp_tree=KDTree(P[:,scalp_ids])
    rows=NamedTuple[]
    for label in ("NAS","LPA","RPA","INI")
        haskey(fid,label) || continue
        pos=fid[label]
        i,d_all=nn(alltree,pos)
        j,d_scalp=nn(scalp_tree,pos)
        q_all=P[:,i];q_scalp=P[:,scalp_ids[j]]
        push!(rows,(label=label,p=pos,all=q_all,scalp=q_scalp,
                    d_all=d_all,d_scalp=d_scalp,
                    source=reference_only ? "FSAVERAGE_REFERENCE_ONLY" : "TARGET_MEASURED_UNVERIFIED_COORD_FRAME"))
    end
    rows
end

function export_csv(rows,proxy,path)
    open(path,"w") do io
        println(io,"label,source,provided_x_mm,provided_y_mm,provided_z_mm,nearest_full_x_mm,nearest_full_y_mm,nearest_full_z_mm,full_mesh_gap_mm,nearest_scalp_x_mm,nearest_scalp_y_mm,nearest_scalp_z_mm,working_scalp_gap_mm")
        for r in rows
            @printf(io,"%s,%s,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f\n",
                 r.label,r.source,r.p...,r.all...,r.d_all,r.scalp...,r.d_scalp)
        end
        if proxy!==nothing
            @printf(io,"INI_PROXY,GEOMETRIC_HEURISTIC,%.5f,%.5f,%.5f,,,,,,,,\n",proxy...)
        end
    end
    println("Saved: $path")
end

function show_view(P,F,rows,proxy; reference_only=true)
    GLMakie.activate!(inline=false)
    verts=[Point3f(P[1,i],P[2,i],P[3,i]) for i in axes(P,2)]
    tris=[GeometryBasics.TriangleFace{Int32}(f...) for f in F]
    fig=Figure(size=(1460,900),backgroundcolor=:white)
    ax=Axis3(fig[1,1],title=reference_only ?
       "Phase A | fsaverage fiducials on REALISTIC head (unverified)" :
       "Phase A | Supplied target-head fiducials (check coordinate frame)",
       aspect=:data,azimuth=pi/4,elevation=0.25)
    mesh!(ax,GeometryBasics.Mesh(verts,tris),color=RGBf(.72,.76,.81),shading=true)
    hidedecorations!(ax);hidespines!(ax)
    queries=[Point3f(r.p...) for r in rows]
    snapall=[Point3f(r.all...) for r in rows]
    snapsurface=[Point3f(r.scalp...) for r in rows]
    scatter!(ax,queries,color=:magenta,markersize=23)
    scatter!(ax,snapall,color=:limegreen,markersize=18)
    scatter!(ax,snapsurface,color=:orange,markersize=14)
    txt=text!(ax,queries,text=[r.label for r in rows],fontsize=18,color=:black)
    lines_all=Point3f[];lines_work=Point3f[]
    for r in rows
        push!(lines_all,Point3f(r.p...));push!(lines_all,Point3f(r.all...))
        push!(lines_work,Point3f(r.p...));push!(lines_work,Point3f(r.scalp...))
    end
    lfull=linesegments!(ax,lines_all,color=:limegreen,linewidth=3)
    lwork=linesegments!(ax,lines_work,color=:darkorange,linewidth=2)
    if proxy!==nothing
        scatter!(ax,[Point3f(proxy...)],color=:purple,markersize=22)
        text!(ax,[Point3f(proxy...)],text=["INI? proxy"],color=:purple,fontsize=15)
    end
    controls=fig[2,1]=GridLayout()
    presets=(("Front",pi/2,0.12),("Side",0.,0.15),("Back",-pi/2,0.12),
             ("Top",pi/2,pi/2-0.03),("Three-quarter",pi/4,0.30))
    for (k,(name,az,el)) in enumerate(presets)
        b=Button(fig,label=name);controls[1,k]=b
        on(b.clicks) do _
            ax.azimuth[]=az;ax.elevation[]=el
        end
    end
    b=Button(fig,label="Toggle gap lines");controls[1,6]=b
    on(b.clicks) do _
        lfull.visible[]=!lfull.visible[]
        lwork.visible[]=!lwork.visible[]
    end
    b=Button(fig,label="Toggle labels");controls[1,7]=b
    on(b.clicks) do _
        txt.visible[]=!txt.visible[]
    end
    b=Button(fig,label="Save PNG");controls[1,8]=b
    on(b.clicks) do _
        out=joinpath(ROOT,"phaseA_landmark_audit.png")
        save(out,fig);println("Saved: $out")
    end
    Label(fig[3,1],"Magenta = supplied reference/test landmarks | Green = nearest full-head vertex | Orange = nearest retained working scalp | Purple = inion proxy, NOT anatomy",fontsize=13)
    # Always save the view, even when the OS/VS Code does not show the window.
    # Display the figure using GLMakie's default screen
    display(fig)
    ACTIVE_VIEW[] = fig
    png = joinpath(ROOT, "phaseA_landmark_audit.png")
    save(png, fig)

    println("Saved landmark visualization PNG: $png")
    println("GLMakie screen created and retained. Check macOS app windows/desktop spaces.")
    return fig
end

function run()
    println("\n=== PHASE A1: REALISTIC STL / ANATOMICAL LANDMARK AUDIT ===")
    target=joinpath(ROOT,"target_landmarks.csv")
    ref=joinpath(ROOT,"bem","fsaverage-fiducials.fif")
    head=get(ENV,"PHASEA_HEAD",joinpath(ROOT,"head_model","realistic_head.stl"))
    reg=get(ENV,"PHASEA_REGISTRATION",joinpath(ROOT,"registration_scalp_refined.toml"))
    for f in (head,reg)
        isfile(f) || error("Missing file: $f")
    end
    reference_only=!isfile(target)
    if reference_only
        isfile(ref) || error("Missing reference fiducials file: $ref")
        fid=reference_fif(ref)
        println("FIDUCIAL SOURCE: FSAVERAGE REFERENCE ONLY (not validated on sculpt)")
    else
        fid=target_csv(target)
        println("FIDUCIAL SOURCE: user-supplied target_landmarks.csv; SAME FRAME expected")
    end
    if head!=joinpath(ROOT,"head_model","realistic_head.stl") && !haskey(ENV,"PHASEA_REGISTRATION")
        error("New head requires its OWN registration; do not reuse existing head transform")
    end
    voxel=parse(Float64,get(ENV,"PHASEA_VOXEL_MM","2.5"))
    P,F=cluster_stl(FileIO.load(head),affine(reg);voxel=voxel)
    rows=audit(P,F,fid;reference_only=reference_only)
    println("Landmark distances in mm: (nearest full-head VERTEX vs retained scalp component)")
    for r in rows
        @printf("  %-3s   full head %6.2f mm   working scalp %6.2f mm   excluded-surface penalty %+6.2f mm\n",
           r.label,r.d_all,r.d_scalp,r.d_scalp-r.d_all)
    end
    proxy=haskey(fid,"INI") ? nothing : posterior_proxy(P,fid)
    if proxy===nothing && !haskey(fid,"INI")
        println("Posterior proxy: none found under conservative geometric conditions")
    elseif proxy!==nothing
        @printf("Posterior geometric proxy (NOT validated inion): [%.2f, %.2f, %.2f] mm\n",proxy...)
    end
    export_csv(rows,proxy,joinpath(ROOT,"phaseA_landmark_audit.csv"))
    println("ATTENTION: nearest-vertex gaps are NOT exact triangle distances.")
    println("ATTENTION: if target_landmarks.csv is missing, displayed NAS/LPA/RPA are from fsaverage, not this head.")
    println("ATTENTION: purple posterior point is a geometric proxy, not a measured inion.")
    show_view(P,F,rows,proxy;reference_only=reference_only)
end
run()
end
