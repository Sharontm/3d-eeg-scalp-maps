"""
3D EEG Scalp Maps -- entry point.

Run with:

    julia --project=. main.jl

Opens the interactive GLMakie dashboard, defaulting to the P3 task,
subject 10, condition "Rare, Correct", at 300 ms. See README.md for
details and for how to cache additional ERP CORE subjects/tasks.
"""

include(joinpath(@__DIR__, "src", "DataLoader.jl"))
include(joinpath(@__DIR__, "src", "Interpolation.jl"))
include(joinpath(@__DIR__, "src", "ERPProcessing.jl"))
include(joinpath(@__DIR__, "src", "Topoplot2D.jl"))
include(joinpath(@__DIR__, "src", "Topoplot3D.jl"))
include(joinpath(@__DIR__, "src", "Dashboard.jl"))

using .Dashboard

fig, screen, _state = Dashboard.run_dashboard(task = "P3", subject = 10, time_ms = 300.0, electrode = "Pz")

if !isinteractive()
    println("Dashboard running. Close the window to exit.")
    wait(screen)
end
