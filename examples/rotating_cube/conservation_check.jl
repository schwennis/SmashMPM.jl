# Energy and angular momentum of the rotating cube (run simulation.jl first, from the repository root)
include(joinpath(@__DIR__, "..", "conservation_tools.jl"))

# the first output is the state before the first step
conservation_check("output/rotating_cube*.h5"; t_range = (1e-9, Inf))
