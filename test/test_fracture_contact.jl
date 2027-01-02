# ---------------------------------------------------------------------------- #
#        Fracture contact: PGS pair impulses + per-particle field choice        #
# ---------------------------------------------------------------------------- #
#   node law     two fields = Bardenhagen (incl. Coulomb friction); momentum
#                exact and heat = kinetic energy loss for many fields; separating
#                pairs and light fields untouched; order independent; heat by
#                mass share, Galilean invariant (Float32); friction per pair kind
#   masks        2 bits per stencil node
#   setup        K fields per body (contact group), invalid input
#   kernels      type stable, allocation free for every kind of field mask
#   simulation   one field per body conserves and DenseGrid ≡ SparseGrid; a narrow crack
#                only separates with the crack side field; dust and
#                crack fields carry the right particles; heat closes the budget
#
# The field choice compares signs (∇D_p · ∇D_I), which rounding can flip at the
# center of a symmetric crack. With several threads the order of the atomic adds
# changes the rounding, so runs with crack fields are only compared statistically.

ncontact(c, m, v, g) = S.contact_node(c, Tuple(m), Tuple(m .* v), Tuple(g))
kin(m, p) = sum(0.5 * dot(pb, pb) / mb for (mb, pb) in zip(m, p) if mb > 0)

# soft, strong material with Grady-Kipp damage (k tiny: no new damage)
soft_breakable() = SolidMaterial(; eos = MurnaghanEOS{Float64}(ρ0 = 1000.0, K0 = 1e7, n = 4.0, η_limit = 0.9),
                                 elasticity = HypoElasticity{Float64}(5e6),
                                 damage = GradyKipp95Damage{Float64}(E = 1.3e7, m = 9.0, k = 1e-10), ρ = 1000.0)

"""
Bar of two welded halves (one body of two parts, one contact group) pulled apart
with ±v (velocity field); the particles within w/2 of x = 0 are completely
damaged (narrow crack, half a cell).
"""
function cracked_bar(contact; grid_type = DenseGrid, v = 5.0, w = 0.006, dx = 0.01)
    half(x) = RectangularPrism(width = 0.1, height = 0.04, depth = 0.04, center = V3(x, 0, 0))
    bar     = Body(Part(half(-0.05), soft_breakable()), Part(half(0.05), soft_breakable());
                   velocity = x -> V3(x[1] < 0 ? -v : v, 0, 0))
    setup   = SimulationSetup(dx = dx, t_max = 1.0, grid_type = grid_type, contact = contact,
                              domain = default_domain(grid_type, BoxDomain((-0.15, -0.07, -0.07), (0.15, 0.07, 0.07))))
    model   = build_mpm_model((bar,), setup)
    for ps in model.particle_sets
        st = ps.particles.mat_state
        for i in eachindex(st)
            abs(ps.particles.pos[i][1]) < w / 2 || continue
            s, d = st[i], st[i].damage_state
            st[i] = S.SolidMaterialState(c = s.c, e = s.e, eos_state = s.eos_state, elastic_state = s.elastic_state,
                                         plastic_state = s.plastic_state,
                                         damage_state = S.GradyKipp95State(1.0, d.first_flaw, d.n_flaws))
        end
    end
    return model
end
v_right(model) = set_momentum(model, 2)[1] / sum(model.particle_sets[2].particles.mass)


# ---------------------------------------------------------------------------- #
#                               Node law (device)                              #
# ---------------------------------------------------------------------------- #
@testset "PGS node law" begin
    rng = Xoshiro(11)

    # two fields (one group each): the result of Bardenhagen, also with Coulomb friction
    tight(μ) = FractureContact(μ_body = μ, split = false, dust = false, min_frac = 0, tol = 1e-15, max_iter = 200)
    e_B = 0.0
    for _ in 1:300, μ in (0.0, 0.4, Inf)
        m = (rand(rng) + 0.1, rand(rng) + 0.1)
        v = (randn(rng, V3), randn(rng, V3))
        g = (randn(rng, V3), randn(rng, V3))
        pb, hb = ncontact(BardenhagenContact(μ = μ), m, v, g)
        pf, hf = ncontact(tight(μ), m, v, g)
        e_B = max(e_B, maximum(norm.(pb .- pf)) / maximum(norm.(m .* v)))
    end
    @test e_B < 1e-12

    # many fields: momentum exact, the heat is the kinetic energy loss, shared by mass
    e_P = e_E = e_share = 0.0
    for _ in 1:300
        m = Tuple(rand(rng, 6) .+ 0.05)
        v = Tuple(randn(rng, V3) for _ in 1:6)
        g = Tuple(randn(rng, V3) for _ in 1:6)
        pn, h = ncontact(FractureContact(), m, v, g)
        P = sum(m .* v)
        e_P = max(e_P, norm(sum(pn) - P) / sum(norm.(m .* v)))
        e_E = max(e_E, abs(sum(h) - (kin(m, m .* v) - kin(m, pn))) / kin(m, m .* v))
        e_share = max(e_share, maximum(abs.(h ./ m .- sum(h) / sum(m))) / (sum(h) / sum(m) + eps()))
        @test all(>=(-1e-14 * kin(m, m .* v)), h)
    end
    @test e_P < 1e-14 && e_E < 1e-12 && e_share < 1e-12

    # three fields in a row approaching each other: no approaching pair left, the
    # result does not depend on the order of the fields (converged, frictionless)
    c0 = FractureContact(μ_body = 0, μ_crack = 0, μ_dust = 0, split = false, dust = false,
                         tol = 1e-15, max_iter = 500)
    m  = (1.0, 2.0, 0.5)
    v  = (V3(3, 0.2, 0), V3(0, 0, 0.1), V3(-2, 0, 0))
    g  = (V3(1, 0, 0), V3(0, 0.1, 0), V3(-1, 0.05, 0))
    pn, _ = ncontact(c0, m, v, g)
    vn = pn ./ m
    for (a, b) in S._field_pairs(Val(3))
        n = normalize(g[a] - g[b])
        @test dot(vn[a] - vn[b], n) < 1e-12
    end
    perm = (3, 1, 2)
    pp, _ = ncontact(c0, m[[perm...]], v[[perm...]], g[[perm...]])
    @test maximum(norm.(pp .- pn[[perm...]])) < 1e-10

    # separating fields and fields below min_frac are not touched
    pn, h = ncontact(FractureContact(), m, (-v[1], v[2], -v[3]), g)
    @test pn == m .* (-v[1], v[2], -v[3]) && all(iszero, h)
    pn, _ = ncontact(FractureContact(min_frac = 0.1), (1.0, 1.0, 1e-3), (v[1], v[3], V3(9, 9, 9)), g)
    @test pn[3] == 1e-3 * V3(9, 9, 9)

    # friction per kind of pair (K = 3 fields per group: base, split, dust)
    c = FractureContact(μ_body = 0.1, μ_crack = 0.5, μ_dust = 0.7)
    @test S.fields_per_group(c) == 3
    @test S._pair_μ(c, 1, 2, Float64) == 0.5      # base / split of group 1: crack flanks
    @test S._pair_μ(c, 1, 4, Float64) == 0.1      # base 1 / base 2: bodies
    @test S._pair_μ(c, 2, 6, Float64) == 0.7      # split 1 / dust 2
    @test S._pair_μ(c, 3, 4, Float64) == 0.7      # dust 1 / base 2
    @test S.fields_per_group(FractureContact(split = false)) == 2
    @test S.dust_slot(FractureContact(split = false)) == 1

    # Float32 at 3 km/s: the heat does not change with the frame
    T  = Float32
    m  = (T(1), T(3), T(2))
    g  = (SVector{3, T}(1, 0.2, 0), SVector{3, T}(-1, 0, 0.1), SVector{3, T}(0, 1, 0))
    v  = (SVector{3, T}(2, 0.5, 0), SVector{3, T}(-1, -0.2, 0), SVector{3, T}(0, -1, 0.3))
    u  = SVector{3, T}(3000, -1000, 500)
    _, h0 = ncontact(FractureContact(), m, v, g)
    pn, h = ncontact(FractureContact(), m, v .+ Ref(u), g)
    @test eltype(h) === T && pn isa NTuple{3, SVector{3, T}}
    @test maximum(abs.(h .- h0)) < 1f-3 * sum(h0)
end

@testset "Field masks" begin
    @test S._mask_all(S.FIELD_SLOT_DUST, 27) == sum(UInt64(2) << (2n) for n in 0:26)
    mask = S._mask_set(S._mask_set(UInt64(0), 5, 1), 26, 2)
    @test S._mask_slot(mask, 5) == 1 && S._mask_slot(mask, 26) == 2 && S._mask_slot(mask, 0) == 0
    @test S._mask_has(mask, 1) && S._mask_has(mask, 2)
    @test !S._mask_has(S._mask_all(S.FIELD_SLOT_DUST, 27), 1)
    @test S._field_pairs(Val(3)) == ((1, 2), (1, 3), (2, 3))
end


# ---------------------------------------------------------------------------- #
#                                    Setup                                     #
# ---------------------------------------------------------------------------- #
@testset "build_mpm_model: fracture fields ($(nameof(G)))" for G in (DenseGrid, SparseGrid)
    model = cracked_bar(FractureContact(); grid_type = G)
    g, fr = model.grid, model.grid.fracture
    @test g isa MultiFieldGrid && S.n_fields(g) == 3 && g.set_field == (1, 1)
    @test fr.set_fields == ((1, 2, 3), (1, 2, 3)) && fr.set_group == (1, 1)
    @test all(s -> length(fr.masks[s]) == length(model.particle_sets[s].particles) && all(iszero, fr.masks[s]), 1:2)
    @test grid_totals(g.fields[1]).M ≈ sum(ps -> sum(ps.particles.mass), model.particle_sets) rtol = 1e-13
    @test grid_totals(g.fields[2]).M == 0 && grid_totals(g.fields[3]).M == 0    # no damage at the start

    # one field per group; two groups
    one = colliding_blocks(; grid_type = G, contact = FractureContact(split = false, dust = false))
    @test S.n_fields(one.grid) == 2 && isnothing(one.grid.fracture)     # no field choice, as Bardenhagen
    @test S.n_fields(colliding_blocks(; grid_type = G, contact = FractureContact(split = false)).grid) == 4

    @test_throws ArgumentError FractureContact(μ_crack = -1)
    @test_throws ArgumentError FractureContact(D_split = 0)
    @test_throws ArgumentError FractureContact(min_frac = 1)
    @test_throws ArgumentError FractureContact(max_iter = 0)
end


# ---------------------------------------------------------------------------- #
#                         Type stability / allocations                         #
# ---------------------------------------------------------------------------- #
@testset "fracture kernels: $(nameof(G))" for G in (DenseGrid, SparseGrid)
    model = cracked_bar(FractureContact(); grid_type = G)
    run!(model, 6)                                  # dust and crack side masks exist now
    g, fr = model.grid, model.grid.fracture
    for s in 1:2
        ps    = model.particle_sets[s]
        picks = [1, findfirst(m -> S._mask_has(m, 1), fr.masks[s]), findfirst(m -> S._mask_has(m, 2), fr.masks[s])]
        @test all(!isnothing, picks)                # base, split and dust particles in every set
        for p in picks
            args = (p, ps.particles, ps.material, S.read_access(g, s), S.write_access(g, s),
                    g.origin, g.inv_dx, model.shapefunction, model.transfer, 1e-9)
            @test_opt S.g2p2g_particle!(args...)
            @test_call S.g2p2g_particle!(args...)
            @test allocs(S.g2p2g_particle!, args...) == 0
        end
    end
    c3 = FractureContact()
    m, v = (1.0, 2.0, 0.5), (V3(1, 0, 0), V3(-1, 0.5, 0), V3(0, 0, 1))
    gr   = (V3(1, 0, 0), V3(-1, 0, 0), V3(0, 1, 0))
    for stage in (BeforeKick(), AfterKick())
        @test_opt S.contact_node(c3, m, m .* v, gr, stage)
        @test allocs(S.contact_node, c3, m, m .* v, gr, stage) == 0
    end

    @test @inferred(step!(model)) isa Float64
    @test_opt target_modules = (SmashMPM,) apply_contact!(model.contact, g, model.transfer, AfterKick())
    @test_opt target_modules = (SmashMPM,) S.grid_reset!(g, model.particle_sets, model.shapefunction)
end


# ---------------------------------------------------------------------------- #
#                                  Simulation                                  #
# ---------------------------------------------------------------------------- #
@testset "One field per body: conservation, DenseGrid ≡ SparseGrid" begin
    # min_frac = 0: no threshold, so the different rounding of the atomic adds stays rounding
    c      = FractureContact(μ_body = 0.3, split = false, dust = false, min_frac = 0)
    models = (dense = colliding_blocks(; contact = c),
              open  = colliding_blocks(; contact = c, grid_type = SparseGrid),
              box   = colliding_blocks(; contact = c, grid_type = SparseGrid, domain = BLOCKS_BOX))
    tot0   = map(m -> grid_totals(m.grid), models)
    P_ref  = sum(ps -> sum(ps.particles.mass), models.dense.particle_sets) * 1.0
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
        @test dev[name].M < 1e-13 && dev[name].P < 1e-12 && dev[name].L < 1e-12
    end
    x_dense = all_positions(models.dense)
    @test maximum(norm.(all_positions(models.open) .- x_dense)) < 1e-10
    @test maximum(norm.(all_positions(models.box)  .- x_dense)) < 1e-10

    # the two-field PGS is Bardenhagen: same trajectories up to the PGS tolerance
    bard = run!(colliding_blocks(; contact = BardenhagenContact(μ = 0.3)), 60)
    @test maximum(norm.(all_positions(bard) .- x_dense)) < 1e-6
end

@testset "Narrow crack: only the crack side field separates ($(nameof(G)))" for G in (DenseGrid, SparseGrid)
    # halves pulled apart with 5 m/s across a crack of half a cell
    function history(c)
        model = cracked_bar(c; grid_type = G)
        tot0  = grid_totals(model.grid)
        v     = Float64[]
        dev   = 0.0
        M_split = 0.0                   # largest mass of the crack side field during the run
        for n in 1:150
            step!(model)
            n % 50 == 0 && push!(v, v_right(model))
            t   = grid_totals(model.grid)
            dev = max(dev, abs(t.M - tot0.M) / tot0.M, norm(t.P - tot0.P) / (tot0.M * 5))
            c.split && (M_split = max(M_split, grid_totals(model.grid.fields[2]).M))
        end
        return v, dev, model, M_split
    end
    v_one,   d_one   = history(FractureContact(split = false, dust = false))
    v_dust,  d_dust  = history(FractureContact(split = false))
    v_split, d_split = history(FractureContact(dust = false))
    v_both,  d_both, model, M_split = history(FractureContact())

    # one field / dust field only: the flanks share nodes, the halves stay bound and oscillate
    @test v_one[1]  < 0 && v_dust[1] < 0
    # crack side field: the halves fly apart (the first step is still bound: the damage
    # is set after the initial P2G, the field choice sees it one step later)
    @test all(>(4.5), v_split) && all(>(4.55), v_both)
    @test maximum(v_both) - minimum(v_both) < 0.05                       # free flight
    @test max(d_one, d_dust, d_split, d_both) < 1e-12                    # mass and momentum exact

    # the fields carry the right particles: the damaged band is dust, the flanks used both
    # sides while they still shared nodes
    g, fr = model.grid, model.grid.fracture
    M_dust = sum(ps -> sum(ps.particles.mass[i] for i in eachindex(ps.particles.mass)
                           if S.particle_dust(ps.material, ps.particles.mat_state[i]); init = 0.0), model.particle_sets)
    @test grid_totals(g.fields[3]).M ≈ M_dust rtol = 1e-12
    @test M_split > 0
    @test sum(f -> grid_totals(f).M, g.fields) ≈ sum(ps -> sum(ps.particles.mass), model.particle_sets) rtol = 1e-13
    G === SparseGrid && @test all(f -> S.missed_count(f.map_read) == 0, g.fields)
end

@testset "Side field mass of the damage data against the particles ($(nameof(G)))" for G in (DenseGrid, SparseGrid)
    # mX = Σ N m_p over the particles that wrote to the split / dust field of the node
    model = run!(cracked_bar(FractureContact(); grid_type = G), 6)
    g, fr = model.grid, model.grid.fracture
    S.g2p2g!(model, model.dt_previous)
    prepare_contact!(model.contact, g, model.particle_sets, model.shapefunction)
    base, d = g.fields[1], fr.damage_write[1]
    ref = zeros(size(d.mX))
    for (s, ps) in enumerate(model.particle_sets), p in eachindex(ps.particles.mass)
        x     = S.grid_position(ps.particles.pos[p], g.inv_dx, g.origin)
        b     = S.get_support_base(model.shapefunction, x)
        a     = S.write_access(base)
        cache = S.stencil_cache(a, model.shapefunction, b)
        for dk in 0:2, dj in 0:2, di in 0:2
            S._mask_slot(fr.masks[s][p], di + 3 * (dj + 3 * dk)) == 0 && continue
            node = Tuple(b) .+ (di, dj, dk)
            I, _ = S.node_slot(a, cache, node...)
            ref[I...] += S.shapefunction(model.shapefunction, x - V3(node)) * ps.particles.mass[p]
        end
    end
    @test maximum(ref) > 0
    @test maximum(abs, d.mX .- ref) < 1e-13 * maximum(ref)
end

@testset "A new crack is split one step after its damage reaches the grid ($(nameof(G)))" for
        G in (DenseGrid, SparseGrid)
    # step 1 scatters the damage, step 2 has no winners yet: the nodal damage gradient decides
    model = cracked_bar(FractureContact(dust = false); grid_type = G)
    run!(model, 2)
    fr = model.grid.fracture
    @test all(s -> any(m -> S._mask_has(m, S.FIELD_SLOT_SPLIT), fr.masks[s]), 1:2)
    usage = fracture_field_usage(model)
    @test all(u -> u.split > 0 && u.dust == 0 && u.base > 0, usage)
    @test fracture_field_usage(colliding_blocks()) == map(ps -> (base = length(ps.particles), split = 0, dust = 0),
                                                          colliding_blocks().particle_sets)

    # delayed response: particle_damage follows D_act, not D
    mat_gk = soft_breakable()
    st_lag = S.remake_state(S.initial_material_state(mat_gk);
                            damage_state = S.GradyKipp95State(0.9, 0.3, Int32(1), Int32(3)))
    @test S.particle_damage(mat_gk, st_lag, Float64) == 0.3

    # isolated damaged particle (D = 1) inside an intact block: nodal average D_I << D_split
    iso = cracked_bar(FractureContact(dust = false); grid_type = G, w = 0.0)
    ps1 = iso.particle_sets[1]
    i_iso = argmin([norm(p - V3(-0.05, 0.0, 0.0)) for p in ps1.particles.pos])
    s_iso, d_iso = ps1.particles.mat_state[i_iso], ps1.particles.mat_state[i_iso].damage_state
    ps1.particles.mat_state[i_iso] = S.remake_state(s_iso;
        damage_state = S.GradyKipp95State(1.0, d_iso.first_flaw, d_iso.n_flaws))
    run!(iso, 2)
    @test all(u -> u.split == 0, fracture_field_usage(iso))
end

@testset "Heat bookkeeping with fracture contact ($(nameof(G)), $scheme)" for
        G in (DenseGrid, SparseGrid), scheme in (APIC, PolyPIC)
    c   = FractureContact(μ_body = 0.3)
    hot = dust_collision(; grid_type = G, transfer = scheme(heating = true), contact = c)
    E0  = energy_budget(hot).total
    err = maximum(1:80) do _
        step!(hot)
        abs(energy_budget(hot).total - E0) / E0
    end
    @test err < 1e-12
    @test energy_budget(hot).internal > 0.1 * E0
end