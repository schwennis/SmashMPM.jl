# ---------------------------------------------------------------------------- #
#              Several external forces and boundary conditions                  #
# ---------------------------------------------------------------------------- #
#   tuple of forces nodal force = sum of the single forces, on every grid type
#   gravity + clamp a hanging block: held at the top, sags below
# ---------------------------------------------------------------------------- #

"Nodal forces of the write state of every field."
node_forces(grid) = map(f -> copy(f.state_write.force), S.gravity_fields(grid))
clear_forces!(grid) = foreach(S.gravity_fields(grid)) do field
    f = field.state_write.force
    foreach(a -> fill!(a, 0), (f.x, f.y, f.z))
end

@testset "Tuple of forces = sum: $(nameof(G)), $(nameof(typeof(contact)))" for
        G in (DenseGrid, SparseGrid), contact in (NoContact(), BardenhagenContact())
    model = colliding_blocks(; grid_type = G, contact)
    grid  = model.grid
    # a write state with mass: P2G of one step without the reset
    S.g2p2g!(model, model.dt_previous)

    single = (ConstantGravity(V3(0, 0, -9.81)), AccelerationField(x -> -2 * x), FFTSelfGravity(1e-2))
    parts  = map(single) do force
        clear_forces!(grid)
        apply_external_forces!(S.init_external_force(force, grid), grid, 0.1)
        node_forces(grid)
    end
    clear_forces!(grid)
    apply_external_forces!(map(f -> S.init_external_force(f, grid), single), grid, 0.1)

    @test all(p -> any(f -> maximum(norm, f) > 0, p), parts)
    @test all(zip(node_forces(grid), parts...)) do (all_forces, a, b, c)
        maximum(norm.(all_forces .- (a .+ b .+ c)); init = 0.0) <= 1e-12 * max(maximum(norm, all_forces; init = 0.0), 1.0)
    end
end

@testset "Gravity and clamp: hanging block, $T" for T in (Float64, Float32)
    g   = SVector{3, T}(0, 0, -9.81)
    mat = NeoHookean(ρ = T(1000), E = T(1e5), ν = T(0.3))
    bar = Body(Part(RectangularPrism(width = T(0.4), height = T(0.4), depth = T(1)), mat))
    # holds the upper 0.25 m of the bar (z > 0.25 m)
    top = Clamp(RectangularPrism(width = T(1), height = T(1), depth = T(0.6), center = SVector{3, T}(0, 0, 0.55)))
    hang(force) = build_mpm_model((bar,), SimulationSetup(dx = T(0.1), t_max = T(0.05), dt_max = T(1),
                                                          external_force = force, boundary_conditions = (top,)))
    one_force  = hang(ConstantGravity(g))
    two_forces = hang((ConstantGravity(g / 4), AccelerationField(x -> 3g / 4)))
    x0 = collect(one_force.particle_sets[1].particles.pos)
    solve!(one_force); solve!(two_forces)
    xa, xb = (collect(m.particle_sets[1].particles.pos) for m in (one_force, two_forces))

    @test maximum(norm.(xa .- xb)) < 100 * eps(T)               # the same total force
    dz = [x[3] - y[3] for (x, y) in zip(xa, x0)]
    z0 = [x[3] for x in x0]
    @test maximum(abs, dz[z0 .> 0.45]) < 10 * eps(T)            # held at the top
    # below: falls, but less than free fall g t² / 2
    lower = -sum(dz[z0 .< -0.4]) / count(z0 .< -0.4)
    @test 1e-3 < lower < 9.81 * 0.05^2 / 2
end
