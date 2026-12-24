# ---------------------------------------------------------------------------- #
#                                Clamped regions                               #
# ---------------------------------------------------------------------------- #
#   nodes        exactly the nodes inside the (moved) shape get the velocity
#   plate        a clamp in an open domain = the walls of a BoxDomain
#   moving       grips pull a bar with the prescribed strain, without slip
# ---------------------------------------------------------------------------- #

@testset "Clamped nodes" begin
    shape = RectangularPrism(width = 0.5, height = 0.7, depth = 0.9, center = (0.05, 0, 0))
    v, t  = V3(2, 0, -1), 0.1
    grid  = DenseGrid(0.1, V3(-1, -1, -1), SVector(21, 21, 21), BoxDomain((-1, -1, -1), (1, 1, 1)))
    s     = grid.state_write
    s.mass .= 3
    s.momentum.x .= 7; s.momentum.y .= 7; s.momentum.z .= 7
    apply_boundary_condition!(Clamp(shape; velocity = v, components = (true, false, true)), grid, t)

    held = [S.inside(shape, V3(-1, -1, -1) + 0.1 * V3(Tuple(I) .- 1) - v * t) for I in CartesianIndices(s.mass)]
    @test 0 < count(held) < length(held)
    @test s.momentum.x ≈ ifelse.(held, 6, 7) && s.momentum.z ≈ ifelse.(held, -3, 7)
    @test all(==(7), s.momentum.y)                              # free component

    # combination: the last one wins; walls are still checked
    apply_boundary_condition!((Clamp(shape), Clamp(shape; velocity = (1, 1, 1))), grid, 0.0)
    @test s.momentum.y[11, 11, 11] ≈ 3
    @test S.needs_walls(NoSlipBoundary()) && !S.needs_walls(Clamp(shape))
end

# plate in the y-z plane, hit by a block; edges held over 2 cells
function clamped_plate(; clamped, grid_type = SparseGrid, contact = NoContact(), T = Float64)
    dx, edge = T(0.1), T(1.6)
    mat   = NeoHookean(ρ = T(1000), E = T(1e6), ν = T(0.3))
    plate = Body(Part(RectangularPrism(width = T(0.2), height = edge, depth = edge), mat))
    block = Body(Part(RectangularPrism(width = T(0.3), height = T(0.3), depth = T(0.3), center = SVector{3, T}(-0.5, 0, 0)), mat);
                 velocity = (5, 0, 0))
    h     = edge / 2 - 2dx                                       # free half width
    frame = setdiff(RectangularPrism(width = T(4), height = 2edge, depth = 2edge),
                    RectangularPrism(width = T(5), height = 2h + dx, depth = 2h + dx))
    setup = SimulationSetup(; dx, t_max = T(0.1), dt_max = T(1e-2), grid_type, contact,
                            domain = clamped ? OpenDomain() : BoxDomain((-2, -h, -h), (2, h, h)),
                            boundary_conditions = clamped ? (Clamp(frame),) : NoSlipBoundary())
    return build_mpm_model((plate, block), setup)
end

@testset "Clamped plate = plate between walls, $(nameof(typeof(contact)))" for contact in
        (NoContact(), BardenhagenContact(μ = 0.3))
    a, b = clamped_plate(; clamped = true, contact), clamped_plate(; clamped = false, contact)
    x0 = collect(a.particle_sets[1].particles.pos)
    solve!(a); solve!(b)
    xa, xb = (collect(m.particle_sets[1].particles.pos) for m in (a, b))
    @test maximum(norm.(xa .- x0)) > 0.02                         # the plate bends
    @test maximum(norm.(xa .- xb)) < 1e-10
    # outermost particles: only the nodes of the clamp in their stencil
    held = [max(abs(x[2]), abs(x[3])) > 0.76 for x in x0]
    @test any(held) && maximum(norm.((xa .- x0)[held])) < 1e-12
end

@testset "Tensile test with moving grips, $T" for T in (Float64, Float32)
    # E = 1e6, ρ = 1000: c ≈ 32 m/s; linear start velocity. The grip faces are at ±1.05 m,
    # so the first held node planes are ±1.1 m: free length 2.2 m
    dx, v, half = T(0.1), T(0.05), T(1)
    mat  = NeoHookean(ρ = T(1000), E = T(1e6), ν = T(0))
    bar  = Body(Part(RectangularPrism(width = T(2.8), height = T(0.4), depth = T(0.4)), mat);
                velocity = x -> SVector{3, T}(v * clamp(x[1] / half, -1, 1), 0, 0))
    grip(s) = Clamp(RectangularPrism(width = T(1.1), height = T(1), depth = T(1),
                                     center = (s * (half + T(0.6)), 0, 0)); velocity = (s * v, 0, 0))
    travel = T(0.01)                                            # of every grip (m)
    ε      = 2 * travel / (2 * T(1.1))
    model = build_mpm_model((bar,), SimulationSetup(; dx, t_max = travel / v, dt_max = T(1),
                            boundary_conditions = (grip(-1), grip(1))))
    x0 = collect(model.particle_sets[1].particles.pos)
    solve!(model)
    p  = model.particle_sets[1].particles
    @test eltype(p.F) === SMatrix{3, 3, T, 9}

    mid  = [abs(x[1]) < 0.3 for x in x0]
    F11  = [F[1, 1] for F in collect(p.F)[mid]]
    @test isapprox(sum(F11) / length(F11) - 1, ε; rtol = 0.03)
    ends = [abs(x[1]) > 1.3 for x in x0]
    slip = [abs(x[1] - y[1] - sign(y[1]) * v * model.t) for (x, y) in zip(p.pos[ends], x0[ends])]
    @test maximum(slip) < 1e-3 * dx
end

@testset "Clamp needs a device shape" begin
    tet = TriangleMesh([V3(0, 0, 0), V3(1, 0, 0), V3(0, 1, 0), V3(0, 0, 1)],
                       NTuple{3, Int32}[(1, 3, 2), (1, 2, 4), (1, 4, 3), (2, 3, 4)])
    @test_throws ArgumentError Clamp(tet)
end

@testset "Tuples of boundary conditions in the setup" begin
    ball  = Sphere(radius = 0.2)
    bodies = (Body(Part(ball, NeoHookean(ρ = 1000.0, E = 1e6, ν = 0.3))),)
    build(bcs) = build_mpm_model(bodies, SimulationSetup(dx = 0.1, t_max = 1.0, boundary_conditions = bcs))
    @test_throws ArgumentError build((Clamp(ball), NoSlipBoundary()))     # walls need a BoxDomain
    @test build(()).boundary_conditions === ()                             # empty: open
    # the model always stores tuples, also for a single condition / force
    @test build(Clamp(ball)).boundary_conditions === (Clamp(ball),)
    @test build(()).external_force === (NoExternalForce(),)
end
