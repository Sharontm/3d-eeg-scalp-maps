module PhaseC6IndependentValidation
using DelimitedFiles, LinearAlgebra, Statistics, Printf

const ROOT = @__DIR__
const TARGET_COUNT = 28
const LANDMARKS = ["NAS", "INI", "LPA", "RPA"]
const CHANGED = Set(["P7", "P8", "PO7", "PO8"])

num(x) = x isa Number ? Float64(x) : parse(Float64, strip(string(x)))
str(x) = strip(string(x))
truthy(x) = lowercase(str(x)) in ("true", "yes", "1", "y", "verified")

function csv_with_header(path)
    isfile(path) || error("Missing file: $path")
    arr, header = readdlm(path, ',', Any, '\n'; header=true)
    names = Dict(lowercase(str(v)) => j for (j, v) in enumerate(vec(header)))
    for key in ("label", "x_mm", "y_mm", "z_mm")
        haskey(names,key) || error("$path missing required column '$key'")
    end
    return arr,names
end

function getfield_or(arr,h,i,key; default="")
    haskey(h,key) ? str(arr[i,h[key]]) : default
end

function load_points(path)
    arr,h = csv_with_header(path)
    points = Dict{String,NamedTuple}()
    for i in axes(arr,1)
        label=uppercase(getfield_or(arr,h,i,"label"))
        isempty(label) && continue
        haskey(points,label) && error("Repeated label $label in $path")
        xyz=[num(arr[i,h[k]]) for k in ("x_mm", "y_mm", "z_mm")]
        all(isfinite,xyz) || error("Non-finite coordinate for $label in $path")
        frame=getfield_or(arr,h,i,"coordinate_frame")
        source=getfield_or(arr,h,i,"source")
        independent=truthy(getfield_or(arr,h,i,"independent"))
        points[label]=(xyz=xyz,frame=frame,source=source,independent=independent)
    end
    return points
end

function sufficient_provenance(x,expected_frame)
    x.independent && !isempty(x.source) && !isempty(x.frame) && x.frame==expected_frame
end

function pairwise_min(points,labels)
    best=(a="",b="",d=Inf)
    count_lt23=0
    for i in 1:(length(labels)-1), j in (i+1):length(labels)
        a,b=labels[i],labels[j]
        d=norm(points[a].xyz-points[b].xyz)
        if d<best.d; best=(a=a,b=b,d=d); end
        count_lt23 += d<23.0
    end
    return best,count_lt23
end

function summarize_errors(name,errors)
    isempty(errors) && return "$name: no independently verified, frame-matched data"
    vals=collect(values(errors))
    return @sprintf("%s: N=%d | median %.2f mm | mean %.2f mm | max %.2f mm",
                    name,length(vals),median(vals),mean(vals),maximum(vals))
end

function run()
    println("\n=== PHASE C6: INDEPENDENT ANATOMICAL VALIDATION READINESS ===")
    baseline_path=joinpath(ROOT,"phaseB7_all28_candidates.csv")
    alternative_path=joinpath(ROOT,"phaseC5_maximin_geometric_ALTERNATIVE_28.csv")
    base=load_points(baseline_path)
    alt=load_points(alternative_path)
    labels=sort!(collect(setdiff(Set(keys(base)),Set(["FPZ"]))))
    length(labels)==TARGET_COUNT || error("Expected 28 target channels, got $(length(labels))")
    Set(labels)==Set(keys(alt)) || error("C5 alternative channel labels differ from B7 28-channel targets")
    max_fixed_shift=maximum(norm(base[k].xyz-alt[k].xyz) for k in labels if !(k in CHANGED))
    max_fixed_shift<1e-4 || error("C5 altered a non-posterior channel; investigate inputs")
    base_min,base_count=pairwise_min(base,labels)
    alt_min,alt_count=pairwise_min(alt,labels)
    @printf("Baseline B7:  %d target channels | minimum gap %.2f mm (%s/%s), pairs <23 mm: %d\n",
            length(labels),base_min.d,base_min.a,base_min.b,base_count)
    @printf("C5 alternative: minimum gap %.2f mm (%s/%s), pairs <23 mm: %d\n",
            alt_min.d,alt_min.a,alt_min.b,alt_count)
    println("Fixed non-posterior channel check: PASS (24 unchanged)")
    println("The 23 mm cutoff is an exploratory geometry screen, NOT an EEG standard.")

    expected_frame="registered_realistic_stl_mm"
    println("\nCoordinate frame identifier required for independent measurements: $expected_frame")
    println("Only use this identifier if you KNOW your measurements are expressed in B7's XYZ frame.")
    println("If a dataset uses a different frame, register it independently before claiming accuracy.")

    landmark_path=joinpath(ROOT,"target_landmarks.csv")
    lm=isfile(landmark_path) ? load_points(landmark_path) : Dict{String,NamedTuple}()
    verified_lm=String[]
    println("\nLandmark provenance audit:")
    for k in LANDMARKS
        if !haskey(lm,k)
            println("  $k: MISSING")
        else
            t=lm[k]
            ok=sufficient_provenance(t,expected_frame)
            ok && push!(verified_lm,k)
            println("  $k: ", ok ? "independent provenance declared + frame matched" : "UNVERIFIED / coordinate frame or provenance missing")
            !ok && println("    source='$(t.source)', frame='$(t.frame)', independent=$(t.independent)")
        end
    end
    println("Verified-provenance landmarks: $(length(verified_lm))/4")

    measurement_path=joinpath(ROOT,"validation_electrodes.csv")
    measurements=isfile(measurement_path) ? load_points(measurement_path) : Dict{String,NamedTuple}()
    matched=sort!(collect(intersect(Set(labels),Set(keys(measurements)))))
    verified=filter(k -> sufficient_provenance(measurements[k],expected_frame),matched)
    invalid=filter(k -> !(k in verified),matched)
    println("\nIndependent electrode-measurement audit:")
    println("  Labels with coordinate rows: $(length(matched))/28")
    println("  Rows with declared independence, provenance and correct frame: $(length(verified))/28")
    !isempty(invalid) && println("  Not considered ground truth: ",join(invalid,", "))
    unexpected=sort!(collect(setdiff(Set(keys(measurements)),Set(labels))))
    !isempty(unexpected) && println("  Non-target labels in measurements: ",join(unexpected,", "))
    errs_base=Dict(k=>norm(base[k].xyz-measurements[k].xyz) for k in verified)
    errs_alt=Dict(k=>norm(alt[k].xyz-measurements[k].xyz) for k in verified)
    println(summarize_errors("B7 reference error",errs_base))
    println(summarize_errors("C5 reference error",errs_alt))
    println("IMPORTANT: the above become anatomical localization-error estimates only if the measurements are genuinely independent and correct.")

    out_csv=joinpath(ROOT,"phaseC6_validation_comparison.csv")
    open(out_csv,"w") do io
        println(io,"label,B7_x_mm,B7_y_mm,B7_z_mm,C5_x_mm,C5_y_mm,C5_z_mm,B7_C5_shift_mm,measurement_available,provenance_verified,measured_error_B7_mm,measured_error_C5_mm")
        for k in labels
            a,b=base[k].xyz,alt[k].xyz
            available=haskey(measurements,k)
            valid=k in verified
            eb=valid ? @sprintf("%.6f",errs_base[k]) : ""
            ea=valid ? @sprintf("%.6f",errs_alt[k]) : ""
            @printf(io,"%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%s,%s,%s,%s\n",
                    k,a[1],a[2],a[3],b[1],b[2],b[3],norm(a-b),string(available),string(valid),eb,ea)
        end
    end
    status=length(verified)==28 && length(verified_lm)==4 ? "PROVENANCE_DECLARED_COMPLETE" : "INCOMPLETE_INDEPENDENT_ANATOMICAL_VALIDATION"
    out_report=joinpath(ROOT,"phaseC6_validation_readiness.txt")
    open(out_report,"w") do io
        println(io,"PHASE C6 — INDEPENDENT VALIDATION READINESS")
        println(io,"Status: $status")
        println(io,"Verified provenance landmarks: $(length(verified_lm))/4")
        println(io,"Frame-matched independently sourced electrodes: $(length(verified))/28")
        println(io,"Reference frame required: $expected_frame")
        println(io,"B7 min pair: $(round(base_min.d,digits=3)) mm, $(base_count) pairs <23 mm")
        println(io,"C5 min pair: $(round(alt_min.d,digits=3)) mm, $(alt_count) pairs <23 mm")
        println(io,summarize_errors("B7",errs_base))
        println(io,summarize_errors("C5",errs_alt))
        println(io,"Provenance declarations are not independent verification of measurement quality.")
        println(io,"Neither B7 nor C5 is designated an anatomically correct 10-10 montage.")
    end
    println("\nREADINESS: $status")
    println("Saved per-channel comparison: $out_csv")
    println("Saved validation-readiness report: $out_report")
    println("No montage selection, modification, or anatomical acceptance performed.")
end
end
PhaseC6IndependentValidation.run()
