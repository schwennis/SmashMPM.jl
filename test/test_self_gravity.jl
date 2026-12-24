gravity(G, grid; kwargs...) = SmashMPM.init_external_force(FFTSelfGravity(G; kwargs...), grid)

"Two spheres with velocity ∓v along x."
function sphere_pair(; grid_type = SparseGrid, contact = NoContact(), v = 0.0, coarsening = 2,
                       G = 1e-2, T = Float64)
    bodies = map((-1, 1)) do side
        shape = Sphere(radius = T(0.2), center = SVector{3, T}(side * T(0.3), 0, 0))
        Body(Part(shape, NeoHookean(ρ = T(1000), E = T(1e6), ν = T(0.3))); velocity = SVector{3, T}(side * T(v), 0, 0))
    end
    setup = SimulationSetup(dx = T(0.1), t_max = T(100), dt_max = T(1e-3),
                            domain = default_domain(grid_type, BoxDomain((-0.7, -0.4, -0.4), (0.7, 0.4, 0.4))),
                            grid_type = grid_type, contact = contact,
                            external_force = FFTSelfGravity(G; coarsening))
    return build_mpm_model(bodies, setup)
end

positions(model) = reduce(vcat, map(set -> Array(set.particles.pos), model.particle_sets))
momentum_x(model) = sum(set -> sum(set.particles.mass .* set.particles.pos.x), model.particle_sets)

@testset "potential against direct summation (coarsening = 1)" begin
    G, dx = 2.0, 0.5
    grid = DenseGrid(dx, zero(V3), SVector(6, 5, 4), padded_box(zero(V3), dx, SVector(6, 5, 4), 0))
    mass = grid.state_write.mass
    rand!(Xoshiro(1), mass)
    force = gravity(G, grid; coarsening = 1)
    apply_external_forces!(force, grid, 0.0)

    g(I, J) = I == J ? -G * 2.3800774 / dx : -G / (dx * norm(Tuple(I - J)))
    φ = [sum(g(I, J) * mass[J] for J in CartesianIndices(mass)) for I in CartesianIndices(mass)]
    @test force.density_grid[CartesianIndices(mass)] ≈ φ rtol = 1e-12
end

@testset "no net force (coarsening = $c)" for c in 1:4
    grid = DenseGrid(0.1, zero(V3), SVector(17, 11, 9), padded_box(zero(V3), 0.1, SVector(17, 11, 9), 0))
    rand!(Xoshiro(1), grid.state_write.mass)
    apply_external_forces!(gravity(1.0, grid; coarsening = c), grid, 0.0)

    f = grid.state_write.force
    @test norm(sum.((f.x, f.y, f.z))) <= 1e-12 * sum(abs, f.x)
end

@testset "two point masses (coarsening = $c, T = $T)" for c in (2, 4), T in (Float32, Float64)
    grid = DenseGrid(one(T), zero(SVector{3, T}), SVector(64, 9, 9), padded_box(zero(SVector{3, T}), one(T), SVector(64, 9, 9), 0))
    grid.state_write.mass[6, 5, 5]  = 1
    grid.state_write.mass[55, 5, 5] = 3
    apply_external_forces!(gravity(one(T), grid; coarsening = c), grid, zero(T))

    F = grid.state_write.force.x
    @test F[6, 5, 5]  ≈  3 / 49^2 rtol = 0.02
    @test F[55, 5, 5] ≈ -3 / 49^2 rtol = 0.02
end

@testset "SparseGrid matches DenseGrid (contact = $(nameof(typeof(contact))), coarsening = $c)" for
        contact in (NoContact(), BardenhagenContact()), c in (2, 3)
    models = map(G -> sphere_pair(; grid_type = G, contact, coarsening = c), (DenseGrid, SparseGrid))
    x0 = positions(models[1])
    foreach(model -> foreach(_ -> step!(model), 1:20), models)

    Δ_dense, Δ_sparse = map(model -> positions(model) .- x0, models)
    @test maximum(norm, Δ_dense) > 0
    @test maximum(norm, Δ_dense .- Δ_sparse) <= 1e-8 * maximum(norm, Δ_dense)
end

@testset "gravity grid grows with an open domain" begin
    model = sphere_pair(v = 20.0)
    size0 = size(only(model.external_force).density_grid)
    p0 = momentum_x(model)
    foreach(_ -> step!(model), 1:100)

    @test size(only(model.external_force).density_grid, 1) > size0[1]
    @test momentum_x(model) ≈ p0 atol = 1e-8
end

@testset "max_nodes" begin
    grid = DenseGrid(0.1, zero(V3), SVector(32, 32, 32), padded_box(zero(V3), 0.1, SVector(32, 32, 32), 0))
    @test_throws ErrorException apply_external_forces!(gravity(1.0, grid; max_nodes = 1000), grid, 0.0)
end