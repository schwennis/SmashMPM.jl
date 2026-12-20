# Energy and angular momentum of the colliding spheres (run colliding_spheres_sim.jl first, from the repository root)
include(joinpath(@__DIR__, "..", "conservation_tools.jl"))

# time window around the collision; adjust it when the impact parameters change
conservation_check("output/colliding_spheres*.h5"; t_range = (0.28, 2.4))
