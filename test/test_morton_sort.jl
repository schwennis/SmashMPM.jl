# ---------------------------------------------------------------------------- #
#                         Morton sort of the particles                         #
# ---------------------------------------------------------------------------- #
#   code         interleaved bits; tiles are contiguous ranges of codes
#   sort         codes ascending, every particle keeps all of its data
#   G2P          bitwise the same per particle; field masks of FractureContact follow
#   simulation   a run with sorting only differs by the rounding of the atomic adds

"Give every particle set a reorder buffer (models of the shared scenes have none)."
add_buffers!(model) = (foreach(ps -> ps.particles_buffer = deepcopy(ps.particles), model.particle_sets); model)

codes_of(model, ps) = S.morton_codes(ps.particles.pos, model.grid.origin, model.grid.inv_dx, model.shapefunction)

"Velocities (G2P) of particle set s in the order of the particle ids."
velocities_by_id(model, s) =
    S.extract_velocities(model.grid, model.particle_sets[s], model.shapefunction, s)[1][sortperm(model.particle_sets[s].particles.id)]

positions_by_id(model) = reduce(vcat, [V3.(ps.particles.pos[sortperm(ps.particles.id)]) for ps in model.particle_sets])

@testset "Morton code" begin
    # reference: interleave bit by bit
    slow(i, j, k) = sum(UInt64(((n - 1 + S.MORTON_BIAS) >> b) & 1) << (3b + a)
                        for b in 0:20, (a, n) in enumerate((i, j, k)) .|> (x -> (x[1] - 1, x[2])))
    rng = Xoshiro(1)
    nodes = [ntuple(_ -> rand(rng, -2^20+1:2^20), 3) for _ in 1:1000]
    @test all(n -> S.morton_code(n...) == slow(n...), nodes)

    # code >> MORTON_TILE_BITS is a code of the tile (also for node indices <= 0)
    box   = vec(collect(Iterators.product(-9:10, -9:10, -9:10)))
    tiles = Dict{UInt64, Set{UInt64}}()
    foreach(n -> push!(get!(tiles, S.morton_code(n...) >> S.MORTON_TILE_BITS, Set{UInt64}()), S.tile_key(S.tile_coord.(n)...)), box)
    @test all(s -> length(s) == 1, values(tiles)) && length(tiles) == length(unique(S.tile_key(S.tile_coord.(n)...) for n in box))

    @test S.morton_code(2^22, 1, 1) == S.morton_code(2^20, 1, 1)       # clamped
    @test S.morton_code(-2^22, 1, 1) == S.morton_code(-2^20 + 1, 1, 1)
    @test S.morton_code(2^20, 2^20, 2^20) < typemax(UInt64)
    @test_opt S.morton_code(1, 2, 3)
    @test allocs(S.morton_code, 1, 2, 3) == 0
end

@testset "Sort keeps every particle ($(nameof(G)), $T)" for G in (DenseGrid, SparseGrid), T in (Float32, Float64)
    model = add_buffers!(run!(colliding_blocks(; grid_type = G, T), 3))
    old   = map(ps -> collect(ps.particles), model.particle_sets)
    v_old = velocities_by_id.(Ref(model), 1:2)
    sort_particles!(model)
    for (ps, before) in zip(model.particle_sets, old)
        after = collect(ps.particles)
        @test issorted(codes_of(model, ps))
        @test after != before                                          # it did something
        @test sort(after, by = p -> p.id) == sort(before, by = p -> p.id)
    end
    @test velocities_by_id.(Ref(model), 1:2) == v_old                  # same grid, same stencils: bitwise
    @test S.sort_particles!(model.particle_sets[1], model.grid.origin, model.grid.inv_dx, model.shapefunction) ==
          1:length(old[1])                                             # sorted already (stable): identity
end

@testset "Lost particles go to the end" begin
    model = add_buffers!(colliding_blocks(; grid_type = SparseGrid))
    ps    = model.particle_sets[1]
    ps.particles.pos.x[5] = NaN
    id = ps.particles.id[5]
    sort_particles!(model)
    @test model.particle_sets[1].particles.id[end] == id
end

@testset "Sort moves the field masks of FractureContact" begin
    model = add_buffers!(colliding_blocks(; grid_type = SparseGrid, contact = FractureContact()))
    masks = model.grid.fracture.masks
    foreach((m, ps) -> m .= ps.particles.id, masks, model.particle_sets)      # label every mask with its particle
    sort_particles!(model)
    @test all(map((m, ps) -> m == ps.particles.id, masks, model.particle_sets))
end

@testset "Run with sorting = run without" begin
    d = maximum((DenseGrid, SparseGrid)) do G
        a = colliding_blocks(; grid_type = G)
        b = add_buffers!(colliding_blocks(; grid_type = G))
        b.sort_interval = 7
        run!(a, 60); run!(b, 60)
        maximum(norm.(positions_by_id(a) .- positions_by_id(b)))
    end
    @test d < 1e-10 * 0.1                                              # dx = 0.1
end

@testset "SimulationSetup(sort_interval = n)" begin
    body  = Body(Part(RectangularPrism(width = 0.4, height = 0.4, depth = 0.4), NeoHookean(ρ = 1000.0, E = 1e6, ν = 0.3));
                 angular_velocity = (0, 0, 5))
    build(; kw...) = build_mpm_model((body,), SimulationSetup(; dx = 0.05, t_max = 1.0, kw...))
    model = build(sort_interval = 4)
    ps    = only(model.particle_sets)
    @test S.has_buffer(ps) && issorted(codes_of(model, ps))            # initial state sorted
    ids = [(step!(model); copy(ps.particles.id)) for _ in 1:4]
    @test ids[1] == ids[2] == ids[3] && issorted(codes_of(model, ps))  # only every 4th step
    @test model.steps_since_sort == 0

    @test_throws ArgumentError build(sort_interval = -1)
    @test_throws ArgumentError sort_particles!(build())                # no buffer
end
