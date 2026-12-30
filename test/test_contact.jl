# ---------------------------------------------------------------------------- #
#               Contact: multi-field grid + Bardenhagen algorithm               #
# ---------------------------------------------------------------------------- #
#   node law     Bardenhagen at one node: approach removed, separation and
#                sliding free, Coulomb stick / slip, momentum exact, heat equals
#                the kinetic energy loss, Galilean invariant (Float32)
#   setup        one field per body (a body of several parts is one group)
#   kernels      type stable and allocation free (Float64, Float32); without
#                contact the contact data is compiled away
#   simulation   conservation on DenseGrid / SparseGrid (open, box) with the
#                same trajectories; friction slows sliding monotonically in μ;
#                the heat bookkeeping closes the energy budget; one group = no contact

node(c, m, v, g) = S.contact_node(c, Tuple(m), Tuple(m .* v), Tuple(g))
kinetic(m, p)    = sum(0.5 * dot(pb, pb) / mb for (mb, pb) in zip(m, p) if mb > 0)

# ---------------------------------------------------------------------------- #
#                               Node law (device)                              #
# ---------------------------------------------------------------------------- #
@testset "Bardenhagen node law" begin
    # body 1 left of body 2: ∇m_1 points to +x (outwards), ∇m_2 to -x
    m  = (1.0, 3.0)
    g  = (V3(2, 0, 0), V3(-1, 0, 0))
    v  = (V3(2, 0.5, 0), V3(-1, -0.2, 0))           # approaching, sliding in y
    p  = m .* v
    vc = sum(p) / sum(m)
    n  = V3(1, 0, 0)

    # frictionless: normal relative velocity removed, tangential untouched
    pn, h = node(BardenhagenContact(), m, v, g)
    vn = pn ./ m
    @test abs(dot(vn[1] - vn[2], n)) < 1e-14
    @test abs(vn[1][2] - v[1][2]) < 1e-15 && abs(vn[2][2] - v[2][2]) < 1e-15
    @test norm(sum(pn) - sum(p)) < 1e-14
    @test all(>=(0), h)
    @test sum(h) ≈ kinetic(m, p) - kinetic(m, pn) rtol = 1e-13

    # separating: free
    pn, h = node(BardenhagenContact(μ = 0.5), m, (-v[1], -v[2]), g)
    @test pn == m .* (-v[1], -v[2]) && h == (0.0, 0.0)

    # no slip (μ = Inf) and stick (μ large enough): both move with the center of mass
    for c in (BardenhagenContact(μ = Inf), BardenhagenContact(μ = 0.5))
        pn, _ = node(c, m, v, g)
        @test maximum(norm.(pn ./ m .- Ref(vc))) < 1e-14
    end

    # slip with Coulomb friction: the slip is reduced by exactly μ δ
    μ  = 0.1
    pn, h = node(BardenhagenContact(μ = μ), m, v, g)
    δ  = dot(v[1] - vc, n)
    @test abs(dot(pn[1] / m[1] - vc, n)) < 1e-14
    @test abs(pn[1][2] / m[1] - v[1][2]) ≈ μ * δ rtol = 1e-13          # tangential: only y here
    @test norm(sum(pn) - sum(p)) < 1e-14 && all(>=(0), h)

    # only the direction of the gradients matters; a massless field changes nothing
    @test maximum(norm.(node(BardenhagenContact(μ = μ), m, v, 7.0 .* g)[1] .- pn)) < 1e-14 * maximum(norm.(pn))
    @test node(BardenhagenContact(), (1.0, 0.0), (v[1], zero(V3)), g)[1] == (p[1], zero(V3))

    # three bodies: momentum exact, the heat is the kinetic energy loss of the node
    rng = Xoshiro(3)
    e_P = e_E = 0.0
    for _ in 1:200
        m3 = Tuple(rand(rng, 3) .+ 0.1)
        v3 = Tuple(randn(rng, V3) for _ in 1:3)
        g3 = Tuple(randn(rng, V3) for _ in 1:3)
        pn, h = node(BardenhagenContact(μ = 0.3), m3, v3, g3)
        P = sum(m3 .* v3)
        e_P = max(e_P, norm(sum(pn) - P) / sum(norm.(m3 .* v3)))
        e_E = max(e_E, abs(sum(h) - (kinetic(m3, m3 .* v3) - kinetic(m3, pn))) / kinetic(m3, m3 .* v3))
    end
    @test e_P < 1e-14 && e_E < 1e-13
end

@testset "Spline mass gradient = B-spline interpolant" begin
    # ∇m(x_I) = Σ_J m_J ∇N_J(x_I) of a random nodal mass field, outwards (minus)
    rng  = Xoshiro(7)
    mass = rand(rng, 5, 5, 5)
    ref  = zero(V3)
    for I in CartesianIndices(mass)
        ξ    = V3(3, 3, 3) - V3(Tuple(I))                  # (x_I - x_J) / Δx
        dN   = V3(S.quadspline_1d(ξ[2]) * S.quadspline_1d(ξ[3]), S.quadspline_1d(ξ[1]) * S.quadspline_1d(ξ[3]),
                  S.quadspline_1d(ξ[1]) * S.quadspline_1d(ξ[2])) .*
               map(x -> abs(x) < 0.5 ? -2x : abs(x) < 1.5 ? -sign(x) * (1.5 - abs(x)) : 0.0, ξ)
        ref -= mass[I] * dN * 10.0                         # inv_dx = 10
    end
    g = S._spline_gradient((a, b, c) -> S._dense_mass(mass, a, b, c), 3, 3, 3, 10.0)
    @test g ≈ ref rtol = 1e-13
end

@testset "Contact heat is Galilean invariant (Float32)" begin
    # same relative motion at 0 and at 3000 m/s: the heat must not change (it is
    # evaluated relative to v_cm, ½|v|² = 4.5e6 J/kg never has to cancel)
    T  = Float32
    m  = (T(1), T(3))
    g  = (SVector{3, T}(1, 0.2, 0), SVector{3, T}(-1, 0, 0.1))
    v  = (SVector{3, T}(2, 0.5, 0), SVector{3, T}(-1, -0.2, 0))
    u  = SVector{3, T}(3000, -1000, 500)
    _, h0 = node(BardenhagenContact(μ = 0.3), m, v, g)
    pn, h = node(BardenhagenContact(μ = 0.3), m, v .+ Ref(u), g)
    @test eltype(h) === T && pn isa NTuple{2, SVector{3, T}}
    @test maximum(abs.(h .- h0)) < 1f-3 * sum(h0)
end


# ---------------------------------------------------------------------------- #
#                                    Setup                                     #
# ---------------------------------------------------------------------------- #
# two blocks and a sphere: as three bodies, or as a projectile of two welded parts
# (one body, two materials) against a target
three_parts(T) = (
    Part(RectangularPrism(width = T(0.3), height = T(0.3), depth = T(0.3), center = SVector{3, T}(-0.4, 0, 0)),
         NeoHookean(ρ = T(1000), E = T(1e6), ν = T(0.3))),
    Part(RectangularPrism(width = T(0.2), height = T(0.3), depth = T(0.3), center = SVector{3, T}(-0.15, 0, 0)),
         NeoHookean(ρ = T(3000), E = T(4e6), ν = T(0.3))),
    Part(Sphere(radius = T(0.2), center = SVector{3, T}(0.35, 0.05, 0)), Aluminum(T)))
three_bodies(T = Float64) = ((a, b, c) = three_parts(T);
    (Body(a; velocity = (1, 0, 0)), Body(b; velocity = (1, 0, 0)), Body(c; velocity = (-1, 0, 0))))
projectile_and_target(T = Float64) = ((a, b, c) = three_parts(T);
    (Body(a, b; velocity = (1, 0, 0)), Body(c; velocity = (-1, 0, 0))))
# the same with the target half a cell in front of the projectile: contact from the first step
touching_target(T = Float64) = (Body(three_parts(T)[1:2]...; velocity = (1, 0, 0)),
    Body(Part(Sphere(radius = T(0.2), center = SVector{3, T}(0.2, 0.05, 0)), Aluminum(T)); velocity = (-1, 0, 0)))

@testset "build_mpm_model: contact fields ($(nameof(G)))" for G in (DenseGrid, SparseGrid)
    setup(; kw...) = SimulationSetup(dx = 0.1, t_max = 1.0, grid_type = G,
                                     domain = G === DenseGrid ? BoxDomain((-1, -1, -1), (1, 1, 1)) : OpenDomain(); kw...)

    @test build_mpm_model(three_bodies(), setup()).grid isa G               # default: one shared grid
    grid = build_mpm_model(three_bodies(), setup(contact = BardenhagenContact())).grid
    @test grid isa MultiFieldGrid && S.n_fields(grid) == 3 && grid.set_field == (1, 2, 3)
    @test all(f -> f isa G, grid.fields)

    # projectile of two welded parts (body 1) against a target (body 2)
    model = build_mpm_model(projectile_and_target(), setup(contact = BardenhagenContact(μ = 0.2)))
    @test length(model.particle_sets) == 3                                  # one particle set per part
    @test S.n_fields(model.grid) == 2 && model.grid.set_field == (1, 1, 2)
    M = map(ps -> sum(ps.particles.mass), model.particle_sets)
    @test grid_totals(model.grid.fields[1]).M ≈ M[1] + M[2] rtol = 1e-13      # every body in its field
    @test grid_totals(model.grid.fields[2]).M ≈ M[3] rtol = 1e-13

    @test_throws ArgumentError BardenhagenContact(μ = -0.1)
end


# ---------------------------------------------------------------------------- #
#                         Type stability / allocations                         #
# ---------------------------------------------------------------------------- #
@testset "contact kernels: $(nameof(G)), $(nameof(typeof(nm))), $T" for
        G in (DenseGrid, SparseGrid), nm in (SplineMassGradient(), ParticleMassGradient()),
        T in (Float64, Float32)
    # three bodies of two material types (heterogeneous tuple), two fields
    setup(; kw...) = SimulationSetup(dx = T(0.1), t_max = T(1), grid_type = G, transfer = PolyPIC(heating = true),
                                     domain = G === DenseGrid ? BoxDomain((-1, -1, -1), (1, 1, 1)) : OpenDomain(); kw...)
    model = with_logger(NullLogger()) do                # NeoHookean cannot take up heat (warning)
        build_mpm_model(touching_target(T), setup(contact = BardenhagenContact(μ = 0.3, normals = nm)))
    end
    g     = model.grid
    # mass gradient buffers only if the normals need them; the P2G is that of a single grid
    @test isnothing(g.mass_gradient) == !(nm isa ParticleMassGradient)
    plain = with_logger(() -> build_mpm_model(projectile_and_target(T), setup()), NullLogger())
    @test typeof(S.write_access(g, 1)) === typeof(S.write_access(plain.grid, 1))

    # G2P2G of one particle into its field
    for s in 1:3
        ps   = model.particle_sets[s]
        args = (1, ps.particles, ps.material, S.read_access(g, s), S.write_access(g, s),
                g.origin, g.inv_dx, model.shapefunction, model.transfer, T(1e-7))
        @test_opt S.g2p2g_particle!(args...)
        @test_call S.g2p2g_particle!(args...)
        @test allocs(S.g2p2g_particle!, args...) == 0
    end

    # node law and node update (the code one thread of the contact kernel runs)
    m, v = (T(1), T(2)), (SVector{3, T}(1, 0, 0), SVector{3, T}(-1, 0.5, 0))
    gr   = (SVector{3, T}(1, 0, 0), SVector{3, T}(-1, 0, 0))
    @test_opt S.contact_node(model.contact, m, m .* v, gr)
    @test allocs(S.contact_node, model.contact, m, m .* v, gr) == 0
    states = map(f -> f.state_write, g.fields)
    S.g2p2g!(model, model.dt_previous)
    prepare_contact!(model.contact, g, model.particle_sets, model.shapefunction)
    cn  = g.contact_nodes
    loc = S.node_location(g, nm)
    @test cn.counts[1] > 0
    if nm isa ParticleMassGradient                  # particle loop of the mass gradient
        args = (1, model.particle_sets[1].particles.pos, model.particle_sets[1].particles.mass, nothing,
                (S._gradient_target(g, 1),), g.origin, g.inv_dx, model.shapefunction)
        @test_opt S.scatter_gradient_particle!(args...)
        @test_call S.scatter_gradient_particle!(args...)
        @test allocs(S.scatter_gradient_particle!, args...) == 0
    end
    for stage in (BeforeKick(), AfterKick())
        @test_opt S.contact_node(model.contact, m, m .* v, gr, stage)
        for class in (S.FewFields{2}(), S.AllFields{2}())
            args = (model.contact, stage, model.transfer, loc, states, g.mass_gradient, g.inv_dx, class, cn.lists[1][1])
            @test_opt S.contact_update!(args...)
            @test_call S.contact_update!(args...)
            @test allocs(S.contact_update!, args...) == 0
        end
    end

    # host side: a whole step stays inferable and in T
    @test @inferred(step!(model)) isa T
    @test_opt target_modules = (SmashMPM,) apply_contact!(model.contact, g, model.transfer, AfterKick())
    @test all(x -> x isa T, energy_budget(model))
end


# ---------------------------------------------------------------------------- #
#                            Contact nodes (work lists)                        #
# ---------------------------------------------------------------------------- #
@testset "Work lists and mass gradient against brute force ($(nameof(G)), $(nameof(typeof(c))))" for
        G in (DenseGrid, SparseGrid),
        c in (BardenhagenContact(normals = ParticleMassGradient()),
              FractureContact(split = false, dust = false, normals = ParticleMassGradient()))
    three   = (Body(three_parts(Float64)[1]; velocity = (1, 0, 0)), Body(three_parts(Float64)[2]; velocity = (1, 0, 0)), touching_target()[2])
    model = run!(build_mpm_model(three, SimulationSetup(dx = 0.1, t_max = 10.0, dt_max = 1e-3, grid_type = G, contact = c,
                 domain = default_domain(G, BoxDomain((-1, -1, -1), (1, 1, 1))))), 3)
    g, cn = model.grid, model.grid.contact_nodes
    @test_throws ErrorException apply_contact!(c, g, model.transfer, BeforeKick())      # lists of the last step
    S.g2p2g!(model, model.dt_previous)
    prepare_contact!(c, g, model.particle_sets, model.shapefunction)
    N = S.n_fields(g)

    # masses and gradients of all fields per node, directly from the particles (no damage: base fields)
    ref = Dict{NTuple{3, Int}, Vector{Tuple{Float64, V3}}}()
    for (s, ps) in enumerate(model.particle_sets), p in eachindex(ps.particles.mass)
        x = S.grid_position(ps.particles.pos[p], g.inv_dx, g.origin)
        b = S.get_support_base(model.shapefunction, x)
        for I in Iterators.product(0:2, 0:2, 0:2)
            node = Tuple(b) .+ I
            Nw   = S.shapefunction(model.shapefunction, x - V3(node))
            data = get!(() -> fill((0.0, zero(V3)), N), ref, node)
            m, q = data[g.set_field[s]]
            data[g.set_field[s]] = (m + Nw * ps.particles.mass[p],
                                    q + Nw * ps.particles.mass[p] * S.M_inv(model.shapefunction, g.inv_dx) * (V3(node) - x) / g.inv_dx)
        end
    end
    part(data) = (M = sum(first, data); findall(d -> S.takes_part(c, d[1], M), data))
    expected   = Dict(node => part(data) for (node, data) in ref if length(part(data)) >= 2)

    loc, found, e_grad = S.node_location(g), 0, 0.0
    for (list, n, class) in zip(cn.lists, cn.counts, S.node_classes(Val(N))), e in view(list, 1:n)
        ids  = S._entry_fields(class, e)
        I    = S.field_index(loc, S._entry_node(e), ids[1])
        node = G === DenseGrid ? I : S.node_index(g.fields[ids[1]].map_write.tile_keys[I[2]], I[1])
        found += expected[node] == collect(ids)
        for f in ids
            q = g.mass_gradient[f][S.field_index(loc, S._entry_node(e), f)...]
            e_grad = max(e_grad, norm(q - ref[node][f][2]) / maximum(d -> norm(d[2]), ref[node]))
        end
    end
    @test found == length(expected) == sum(cn.counts) > 10      # every contact node exactly once, with its fields
    @test e_grad < 1e-12
end


# ---------------------------------------------------------------------------- #
#                                  Simulation                                  #
# ---------------------------------------------------------------------------- #
@testset "Conservation with contact, DenseGrid ≡ SparseGrid: $(nameof(typeof(tr))), $(nameof(typeof(nm)))" for
        (tr, nm) in ((APIC(), SplineMassGradient()), (PolyPIC(heating = true), SplineMassGradient()),
                     (APIC(), ParticleMassGradient()))

    c      = BardenhagenContact(μ = 0.3, normals = nm)
    models = (dense = colliding_blocks(; transfer = tr, contact = c),
              open  = colliding_blocks(; transfer = tr, contact = c, grid_type = SparseGrid),
              box   = colliding_blocks(; transfer = tr, contact = c, grid_type = SparseGrid, domain = BLOCKS_BOX))
    tot0   = map(m -> grid_totals(m.grid), models)
    P_a0   = set_momentum(models.dense, 1)
    P_ref  = sum(ps -> sum(ps.particles.mass), models.dense.particle_sets) * 1.0    # M × 1 m/s
    dev    = map(_ -> (M = 0.0, P = 0.0, L = 0.0), models)
    for _ in 1:60
        foreach(step!, models)
        dev = map(models, tot0, dev) do m, t0, d
            t = grid_totals(m.grid)
            (M = max(d.M, abs(t.M - t0.M) / t0.M), P = max(d.P, norm(t.P - t0.P) / P_ref),
             L = max(d.L, norm(t.L - t0.L) / norm(t0.L)))
        end
    end

    @testset "$name" for name in keys(models)
        @test dev[name].M < 1e-13
        @test dev[name].P < 1e-12
        @test dev[name].L < 1e-12          # equal and opposite impulses at the same node
    end
    @test norm(set_momentum(models.dense, 1) - P_a0) > 0.2 * norm(P_a0)     # they did collide

    x_dense = all_positions(models.dense)
    @test maximum(norm.(all_positions(models.open) .- x_dense)) < 1e-12
    @test maximum(norm.(all_positions(models.box)  .- x_dense)) < 1e-12
    @test all(m -> all(f -> S.missed_count(f.map_read) == 0, m.grid.fields), (models.open, models.box))
end

"""
Two elastic blocks face to face, approaching with ±va (x) and sliding with ±vt (y).
The faces lie on node planes (x = -0.4, 0, 0.1, 0.5; nodes at multiples of dx), one
cell apart: the expectations below depend on where the faces sit relative to the nodes.
"""
function sliding_blocks(; contact, grid_type = DenseGrid, va = 0.3, vt = 1.0)
    mat = NeoHookean(ρ = 1000.0, E = 1e6, ν = 0.3)
    box(x) = RectangularPrism(width = 0.4, height = 0.4, depth = 0.4, center = V3(x, 0, 0))
    bodies = (Body(Part(box(-0.2), mat); velocity = V3(va, vt, 0)), Body(Part(box(0.3), mat); velocity = V3(-va, -vt, 0)))
    setup  = SimulationSetup(dx = 0.1, t_max = 10.0, dt_max = 1e-3, grid_type = grid_type, contact = contact,
                             domain = BoxDomain((-1.2, -1.0, -1.0), (1.2, 1.0, 1.0)))
    return build_mpm_model(bodies, setup)
end

@testset "Friction: sliding slows down monotonically in μ ($(nameof(typeof(nm))))" for
        nm in (SplineMassGradient(), ParticleMassGradient())
    # tangential velocity of body 1 after the contact phase (0.2 s), started with 1 m/s
    vt(c) = (m = run!(sliding_blocks(contact = c), 200); set_momentum(m, 1)[2] / sum(m.particle_sets[1].particles.mass))
    v_0, v_03, v_inf = vt(BardenhagenContact(normals = nm)), vt(BardenhagenContact(μ = 0.3, normals = nm)),
                       vt(BardenhagenContact(μ = Inf, normals = nm))
    @test v_0 > 0.95                    # frictionless: only the (tilted) normals at the edges act tangentially
    @test v_0 > v_03 > v_inf            # Coulomb friction
    @test vt(NoContact()) < v_inf       # one shared grid: the blocks stick together, even in the normal direction
end

@testset "Heat bookkeeping with contact ($(nameof(G)), $scheme)" for G in (DenseGrid, SparseGrid), scheme in (APIC, PolyPIC)
    # pressureless dust: the contact is perfectly inelastic, all of its loss becomes heat
    c    = BardenhagenContact(μ = 0.3)
    cold = run!(dust_collision(; grid_type = G, transfer = scheme(), contact = c), 80)
    hot  = dust_collision(; grid_type = G, transfer = scheme(heating = true), contact = c)
    E0   = energy_budget(hot).total
    err  = maximum(1:80) do _
        step!(hot)
        abs(energy_budget(hot).total - E0) / E0
    end
    E_cold, E_hot = energy_budget(cold), energy_budget(hot)

    @test (E0 - E_cold.total) / E0 > 0.1                               # without heating: lost
    @test err < 1e-12                                                  # K + U + pending conserved
    @test E_hot.internal > 0.1 * E0
    e_ref = E0 / sum(ps -> sum(ps.particles.mass), hot.particle_sets)
    @test minimum(ps -> minimum(st -> st.e, ps.particles.mat_state), hot.particle_sets) > -1e-12 * e_ref
    @test E_hot.kinetic ≈ E_cold.kinetic rtol = 1e-10
end

"""
Two stressed cubes (edge 6 cells) one cell apart, approaching with ±5 m/s. `shift`
moves both in x: 0.005 puts their faces on node planes (x = -0.06, 0, 0.01, 0.07),
0 puts them halfway between nodes. Returns (hot, cold, plain): heating, no heating,
heating without contact. `cfl`: CFL number of the time steps.
"""
function stressed_cubes(c, G; shift = 0.005, cfl = 0.4)
    solid() = SolidMaterial(; eos = MurnaghanEOS{Float64}(ρ0 = 1000.0, K0 = 1e7, n = 4.0, η_limit = 0.9),
                            elasticity = HypoElasticity{Float64}(5e6), ρ = 1000.0)
    cube(x, v) = Body(Part(RectangularPrism(width = 0.06, height = 0.06, depth = 0.06, center = V3(x + shift, 0.01, 0)), solid());
                      velocity = V3(v, 0, 0))
    model(tr, contact) = build_mpm_model((cube(-0.035, 5.0), cube(0.035, -5.0)),
        SimulationSetup(dx = 0.01, t_max = 1.0, cfl_number = cfl, grid_type = G, transfer = tr, contact = contact,
                        domain = G === DenseGrid ? BoxDomain((-0.13, -0.09, -0.09), (0.14, 0.11, 0.09)) : OpenDomain()))
    return model(APIC(heating = true), c), model(APIC(), c), model(APIC(heating = true), NoContact())
end

"Largest total energy (relative to the start) of a model over `n` steps, stepping all `models`."
function max_energy_growth!(model, models, n)
    E0 = energy_budget(model).total
    e_max = 0.0
    for _ in 1:n
        foreach(step!, models)
        e_max = max(e_max, energy_budget(model).total / E0)
    end
    return e_max
end

@testset "Stressed contact with heating creates no energy ($(nameof(typeof(c))), $(nameof(G)))" for
        c in (BardenhagenContact(μ = 0.3), FractureContact(μ_body = 0.3)), G in (DenseGrid, SparseGrid)
    # Every field sees a free surface at the contact: the stress kicks the edge nodes towards
    # the other body. That velocity is the contact force, not dissipation (AfterKick books
    # only the friction work). Booking it as heat made the total grow every step.
    hot, cold, plain = stressed_cubes(c, G)
    E0 = energy_budget(hot).total
    e_max = max_energy_growth!(hot, (hot, cold, plain), 200)
    @test e_max <= 1 + 1e-3                                         # was +3 % here, ×3 in a stiff impact
    @test energy_budget(hot).total > energy_budget(cold).total      # the heat is booked
    @test energy_budget(hot).total / E0 > energy_budget(plain).total / E0 - 0.05   # loses about as much as one grid
end

@testset "Stressed contact with heating, faces between nodes: overshoot shrinks with dt" begin
    # With the faces halfway between nodes the total overshoots by ~3 % at CFL 0.4 (with and
    # without contact). energy_budget takes the grid kinetic energy of the kicked state, half
    # a step off the elastic energy; during the compression ~2 % of E0 per step change form.
    # A time integration effect, not an energy source: it vanishes with dt
    # (diagnostics/heating_energy_timestep.jl: 3.0 / 1.3 / 0.5 % at CFL 0.4 / 0.2 / 0.1).
    overshoot(cfl) = ((hot, cold, plain) = stressed_cubes(BardenhagenContact(μ = 0.3), DenseGrid; shift = 0.0, cfl);
                      max_energy_growth!(hot, (hot,), round(Int, 31 * 0.4 / cfl) + 10) - 1)
    o4, o2 = overshoot(0.4), overshoot(0.2)
    @test o4 > 0.01                     # the effect is there (else this test checks nothing)
    @test o2 < 0.6 * o4                 # and shrinks at least ∝ dt
end

@testset "One body of several parts is the shared grid ($(nameof(G)))" for G in (DenseGrid, SparseGrid)
    # a spinning body of a soft and a hard part, welded together: with contact its parts
    # share one field, i.e. the same physics as without contact (only rounding differs)
    soft = NeoHookean(ρ = 1000.0, E = 1e6, ν = 0.3)
    hard = NeoHookean(ρ = 2000.0, E = 4e6, ν = 0.25)
    body = Body(Part(RectangularPrism(width = 0.4, height = 0.4, depth = 0.4, center = V3(-0.2, 0, 0)), soft),
                Part(RectangularPrism(width = 0.3, height = 0.3, depth = 0.3, center = V3(0.15, 0.05, 0)), hard);
                velocity = V3(1, 0, 0.1), angular_velocity = V3(0, 1, 3))
    setup(contact) = SimulationSetup(dx = 0.1, t_max = 10.0, dt_max = 1e-3, grid_type = G, contact = contact,
                                     domain = G === DenseGrid ? BoxDomain((-1, -1, -1), (1, 1, 1)) : OpenDomain())
    plain   = run!(build_mpm_model((body,), setup(NoContact())), 40)
    grouped = run!(build_mpm_model((body,), setup(BardenhagenContact())), 40)
    @test S.n_fields(grouped.grid) == 1
    @test maximum(norm.(all_positions(grouped) .- all_positions(plain))) < 1e-12
end

@testset "Walls act on every field" begin
    model = colliding_blocks(; contact = BardenhagenContact(), boundary_conditions = NoSlipBoundary())
    run!(model, 5)
    @test all(model.grid.fields) do f
        ilo, ihi = S.free_nodes(f.domain, f.origin, f.inv_dx)
        p = f.state_read.momentum
        all(iszero, view(p.x, 1:ilo[1]-1, :, :)) && all(iszero, view(p.y, :, 1:ilo[2]-1, :)) &&
            all(iszero, view(p.z, :, :, ihi[3]+1:size(p.z, 3)))
    end
end