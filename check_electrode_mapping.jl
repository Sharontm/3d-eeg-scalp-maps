using DelimitedFiles
using Statistics
using Printf

# Load candidate electrode positions
csv_path = joinpath(
    @__DIR__, "electrodes_on_sculpt_CANDIDATES.csv"
)

data, _ = readdlm(csv_path, ',', Any, '\n'; header=true)

labels = uppercase.(strip.(string.(data[:, 1])))
xyz = Float64.(data[:, 2:4])
voltages = Float64.(data[:, 5])
gaps = Float64.(data[:, 6])

index = Dict(label => i for (i, label) in enumerate(labels))

electrode_position(name) = vec(xyz[index[name], :])

function report_check(description, passed)
    println(passed ? "PASS: " : "CHECK: ", description)
end

println("\n=== ELECTRODE MAPPING VALIDATION ===")

println("Number of electrodes: ", length(labels))
println("Unique labels: ", length(unique(labels)))

@printf("Median projection gap: %.2f mm\n", median(gaps))
@printf("Maximum projection gap: %.2f mm\n", maximum(gaps))

# MRI RAS coordinates:
# +X = anatomical right
# +Y = anterior/front
# +Z = superior/up

println("\n=== LEFT / RIGHT CHECKS ===")

for (left, right) in [
    ("FP1", "FP2"),
    ("C3", "C4"),
    ("O1", "O2")
]
    report_check(
        "$left is left of $right",
        electrode_position(left)[1] < electrode_position(right)[1]
    )
end

println("\n=== FRONT / BACK CHECKS ===")

for (front, back) in [
    ("FP1", "FZ"),
    ("FZ", "CZ"),
    ("CZ", "PZ"),
    ("PZ", "O1")
]
    report_check(
        "$front is anterior to $back",
        electrode_position(front)[2] > electrode_position(back)[2]
    )
end

println("\n=== TOP CHECK ===")

report_check(
    "Cz is above Fz and Pz",
    electrode_position("CZ")[3] > electrode_position("FZ")[3] &&
    electrode_position("CZ")[3] > electrode_position("PZ")[3]
)

println("\n=== LARGEST PROJECTION GAPS ===")

for i in sortperm(gaps, rev=true)[1:min(8, length(gaps))]
    @printf("%-5s : %.2f mm\n", labels[i], gaps[i])
end

println("\nDiagnostic checks completed.")
println("Anatomical landmark validation is still required.")
