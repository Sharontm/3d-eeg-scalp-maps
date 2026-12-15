module PhaseC5PosteriorDecisionAudit
using DelimitedFiles, LinearAlgebra, Statistics, Printf
const ROOT = @__DIR__
const CHANGED = ("P7", "P8", "PO7", "PO8")
const SPACING_REVIEW_MM = 23.0

number(v) = v isa Number ? Float64(v) : parse(Float64, strip(string(v)))
function rows_with_headers(file)
    isfile(file) || error("Missing input file: $file")
    arr, header = readdlm(file, ',', Any, '\n'; header=true)
    h = Dict(lowercase(strip(string(v))) => j for (j, v) in enumerate(vec(header)))
    return arr, h
end
function col(arr, h, i, name)
    key=lowercase(name)
    haskey(h,key) || error("Missing CSV column $name")
    arr[i,h[key]]
end
function load_positions(file)
    arr,h=rows_with_headers(file)
    sites=Dict{String,Vector{Float64}}()
    for i in axes(arr,1)
        lab=uppercase(strip(string(col(arr,h,i,"label"))))
        haskey(sites,lab) && error("Repeated label $lab in $file")
        sites[lab]=[number(col(arr,h,i,k)) for k in ("x_mm","y_mm","z_mm")]
    end
    sites
end
function load_scenarios(file)
    arr,h=rows_with_headers(file)
    scenarios=NamedTuple[]
    for i in axes(arr,1)
        pf=number(col(arr,h,i,"P_fraction"))
        qf=number(col(arr,h,i,"PO_fraction"))
        xyz=Dict{String,Vector{Float64}}()
        for k in CHANGED
            xyz[k]=[number(col(arr,h,i,"$(k)_$(axis)_mm")) for axis in ("x","y","z")]
        end
        push!(scenarios,(pf=pf,qf=qf,xyz=xyz))
    end
    scenarios
end
function all_pairs(sites,labels)
    pairs=NamedTuple[]
    for i in 1:(length(labels)-1), j in (i+1):length(labels)
        a,b=labels[i],labels[j]
        push!(pairs,(a=a,b=b,d=norm(sites[a]-sites[b])))
    end
    sort!(pairs,by=p->p.d)
    pairs
end
function mirror_gap(sites,left,right)
    p=sites[left];q=sites[right]
    norm([-p[1],p[2],p[3]]-q)
end
function metrics(sites,labels,baseline)
    pp=all_pairs(sites,labels)
    small=filter(p->p.d<SPACING_REVIEW_MM,pp)
    changed_shift=mean(norm(sites[k]-baseline[k]) for k in CHANGED)
    pm=mirror_gap(sites,"P7","P8")
    pom=mirror_gap(sites,"PO7","PO8")
    return (min_gap=first(pp).d,closest=first(pp),small=small,
        review_count=length(small),shift=changed_shift,
        p_mirror=pm,po_mirror=pom,mirror_mean=(pm+pom)/2)
end
# Non-dominated for three GEOMETRIC objectives: larger minimum spacing,
# smaller mean L/R mirror gap, and smaller displacement from B7.
function dominates(a,b)
    x=(a.m.min_gap>=b.m.min_gap-1e-8 &&
       a.m.mirror_mean<=b.m.mirror_mean+1e-8 &&
       a.m.shift<=b.m.shift+1e-8)
    strict=(a.m.min_gap>b.m.min_gap+1e-8 ||
            a.m.mirror_mean<b.m.mirror_mean-1e-8 ||
            a.m.shift<b.m.shift-1e-8)
    x && strict
end
function run()
    println("\n=== PHASE C5: 28-CHANNEL COUPLED-POSTERIOR DECISION AUDIT ===")
    basefile=joinpath(ROOT,"phaseB7_all28_candidates.csv")
    tablefile=joinpath(ROOT,"phaseC4_coupled_posterior_sensitivity.csv")
    baseline=load_positions(basefile)
    scenarios=load_scenarios(tablefile)
    labels=sort!(collect(setdiff(Set(keys(baseline)),Set(["FPZ"]))))
    length(labels)==28 || error("Expected 28 target channels excluding FPZ, got $(length(labels))")
    all(haskey(baseline,k) for k in CHANGED) || error("B7 lacks some posterior channels")
    unique_keys=Set((s.pf,s.qf) for s in scenarios)
    length(unique_keys)==length(scenarios) || error("Repeated fraction combinations")
    @printf("Baseline target channels: %d | C4 alternatives: %d\n",length(labels),length(scenarios))
    baseline_metrics=metrics(baseline,labels,baseline)
    @printf("Original B7: closest %s-%s = %.2f mm | %d pairs below %.1f mm\n",
        baseline_metrics.closest.a,baseline_metrics.closest.b,
        baseline_metrics.min_gap,baseline_metrics.review_count,SPACING_REVIEW_MM)
    audits=NamedTuple[]
    for s in scenarios
        d=Dict(k=>copy(v) for (k,v) in baseline)
        for k in CHANGED; d[k]=copy(s.xyz[k]); end
        m=metrics(d,labels,baseline)
        push!(audits,(pf=s.pf,qf=s.qf,sites=d,m=m))
    end
    println("\nP frac | PO frac | smallest gap (pair) | pairs < 23 | mean mirror | mean shift B7 | Pareto")
    pareto=[!any(dominates(other,a) for other in audits if other !== a) for a in audits]
    for (a,flag) in zip(audits,pareto)
        @printf(" %.2f  |  %.2f   |  %5.2f (%s-%s) |     %2d     |   %5.2f    |   %5.2f     | %s\n",
            a.pf,a.qf,a.m.min_gap,a.m.closest.a,a.m.closest.b,
            a.m.review_count,a.m.mirror_mean,a.m.shift,flag ? "YES" : "no")
    end
    bestidx=argmax([a.m.min_gap for a in audits])
    best=audits[bestidx]
    @printf("\nLargest MINIMUM geometric spacing on tested grid: P=%.2f, PO=%.2f, %.2f mm\n",
        best.pf,best.qf,best.m.min_gap)
    @printf("This still has %d pairs below %.1f mm; it is NOT automatically accepted.\n",
        best.m.review_count,SPACING_REVIEW_MM)
    println("Close-pair details for that scenario:")
    for pair in best.m.small
        @printf("  %-4s %-4s %.2f mm\n",pair.a,pair.b,pair.d)
    end
    out=joinpath(ROOT,"phaseC5_full_montage_alternative_audit.csv")
    open(out,"w") do io
        println(io,"P_fraction,PO_fraction,minimum_spacing_mm,nearest_A,nearest_B,close_pair_count_lt23,mean_mirror_gap_mm,P_mirror_gap_mm,PO_mirror_gap_mm,mean_four_site_B7_displacement_mm,pareto_nondominated")
        for (a,flag) in zip(audits,pareto)
            @printf(io,"%.2f,%.2f,%.6f,%s,%s,%d,%.6f,%.6f,%.6f,%.6f,%s\n",
                a.pf,a.qf,a.m.min_gap,a.m.closest.a,a.m.closest.b,
                a.m.review_count,a.m.mirror_mean,a.m.p_mirror,a.m.po_mirror,
                a.m.shift,string(flag))
        end
    end
    # Export an ALTERNATIVE for inspection only; baseline remains untouched.
    candidatefile=joinpath(ROOT,"phaseC5_maximin_geometric_ALTERNATIVE_28.csv")
    open(candidatefile,"w") do io
        println(io,"label,x_mm,y_mm,z_mm,changed_from_B7,source")
        for k in labels
            p=best.sites[k]
            source=k in CHANGED ? "C4_coupled_geometric_alternative" : "B7_unchanged"
            @printf(io,"%s,%.6f,%.6f,%.6f,%s,%s\n",k,p[1],p[2],p[3],string(k in CHANGED),source)
        end
    end
    println("\nSaved decision audit: $out")
    println("Saved SEPARATE inspection alternative: $candidatefile")
    println("Original phaseB7_all28_candidates.csv was not modified.")
    println("No anatomical validation performed; spacing and mirror symmetry alone cannot select correct EEG locations.")
end
end
PhaseC5PosteriorDecisionAudit.run()
