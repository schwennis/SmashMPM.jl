# ---------------------------------------------------------------------------- #
#          Frictional heating of the contact force (AfterKick stage)           #
# ---------------------------------------------------------------------------- #
# Nairn, Bardenhagen & Smith (2018), Comput. Part. Mech. 5, 285-296, Eqs. 27, 33-36:
#   sticking     no heat, however large the kick of a light field (the impulse is
#                the reaction to the kick, no dissipation); also for μ = Inf
#   sliding      friction impulse J = μ λ_n times the mean slip speed ½ (s_s + s_f)
#                of the step, or J s_f² / (2 (s_f - s_s)) if the slip starts within
#                the step (s_s ≤ 0)
#   bounds       0 ≤ heat ≤ kinetic energy removed by the correction, momentum exact
#                (random nodes, 2, 3 and 6 fields)
#   two fields   BardenhagenContact and FractureContact book the same heat
#   frame        Galilean invariant (Float32 at km/s)
#
# Geometry of the hand-made cases: field 1 left of field 2, normal n = +x
# (∇m outwards), slip along y. Field 1 is light (edge node of a projectile).

# node law at the AfterKick stage: v = kicked velocities, v_before = before the kick
after_kick(c, m, v, g, v_before) =
    S.contact_node(c, Tuple(m), Tuple(m .* v), Tuple(g), S.AfterKickNode(Tuple(m .* v_before)))
kinetic_loss(m, p, pn) = sum(0.5 * (dot(a, a) - dot(b, b)) / mb for (mb, a, b) in zip(m, p, pn) if mb > 0)

# both contact laws with two fields (one group each); tight PGS tolerance
two_field_laws(μ) = (BardenhagenContact(μ = μ),
                     FractureContact(μ_body = μ, split = false, dust = false, min_frac = 0,
                                     tol = 1e-15, max_iter = 200))

@testset "Friction heat: sticking books nothing" begin
    m  = (1e-3, 1.0)                             # light field 1
    g  = (V3(2, 0, 0), V3(-1, 0, 0))
    vb = (V3(0, 1600, 0), zero(V3))              # sliding at 1600 m/s before the kick
    for c in (two_field_laws(Inf)..., two_field_laws(0.6)...)
        # μ = Inf: always sticking; μ = 0.6: μ λ_n = 3000 m_red > m_red |v_t| = 1600 m_red
        v = isinf(c isa BardenhagenContact ? c.μ : c.μ_body) ?
            (V3(5000, 8000, 0), zero(V3)) :      # huge kick of the light field
            (V3(5000, 1600, 0), zero(V3))
        pn, h = after_kick(c, m, v, g, vb)
        @test all(iszero, h)
        vn = pn ./ m
        @test norm(vn[1] - vn[2]) < 1e-9 * norm(v[1])   # sticking: common velocity
    end
    # frictionless: no heat either
    for c in two_field_laws(0.0)
        _, h = after_kick(c, m, (V3(500, 1600, 0), zero(V3)), g, vb)
        @test all(iszero, h)
    end
    # no approach after the kick (no normal force): no friction, no heat
    for c in two_field_laws(0.6)
        _, h = after_kick(c, m, (V3(-500, 1600, 0), zero(V3)), g, vb)
        @test all(iszero, h)
    end
end

@testset "Friction heat: sliding (Nairn et al. 2018, Eqs. 34 and 36)" begin
    m     = (1e-3, 1.0)
    g     = (V3(2, 0, 0), V3(-1, 0, 0))
    m_red = prod(m) / sum(m)
    μ     = 0.6
    # (kicked v_1, v_1 before the kick, expected heat): approach 500 m/s -> J = μ m_red 500
    J = μ * m_red * 500
    cases = (
        (V3(500, 1600, 0), V3(0, 1600, 0),  J * 0.5 * (1600 + 1300)),          # sliding all the step
        (V3(500, 2600, 0), V3(0, 1600, 0),  J * 0.5 * (1600 + 2300)),          # tangential kick
        (V3(500, 1600, 0), V3(0, -200, 0),  J * 1300^2 / (2 * (1300 + 200))),  # slip starts in the step
    )
    for c in two_field_laws(μ), (v1, vb1, W) in cases
        v, vb = (v1, zero(V3)), (vb1, zero(V3))
        pn, h = after_kick(c, m, v, g, vb)
        @test sum(h) ≈ W rtol = 1e-10
        @test norm(sum(pn) - sum(m .* v)) < 1e-12 * norm(sum(m .* v))
        @test sum(h) <= kinetic_loss(m, m .* v, pn) * (1 + 1e-12)       # the bound does not act here
        @test h[1] / h[2] ≈ m[1] / m[2] rtol = 1e-12                      # shared by mass
    end
end

@testset "Friction heat: bounds and momentum (random nodes)" begin
    rng = Xoshiro(23)
    e_P = 0.0
    bound_ok = nonneg_ok = true
    laws(μ) = (BardenhagenContact(μ = μ), FractureContact(μ_body = μ, μ_crack = μ, μ_dust = μ))
    for _ in 1:400, n_f in (2, 3, 6), μ in (0.0, 0.3, Inf)
        m  = Tuple(rand(rng, n_f) .+ 1e-3)
        v  = Tuple(randn(rng, V3) for _ in 1:n_f)
        vb = Tuple(randn(rng, V3) for _ in 1:n_f)
        g  = Tuple(randn(rng, V3) for _ in 1:n_f)
        for c in laws(μ)
            pn, h = after_kick(c, m, v, g, vb)
            P  = sum(m .* v)
            e_P = max(e_P, norm(sum(pn) - P) / sum(norm.(m .* v)))
            loss = kinetic_loss(m, m .* v, pn)
            nonneg_ok &= all(>=(0), h)
            bound_ok  &= sum(h) <= max(loss, 0.0) * (1 + 1e-12) + 1e-15
        end
    end
    @test e_P < 1e-12
    @test nonneg_ok
    @test bound_ok
end

@testset "Friction heat: Bardenhagen = FractureContact for two fields" begin
    rng = Xoshiro(29)
    e_h = 0.0
    n_heat = 0
    for _ in 1:400, μ in (0.1, 0.4)
        m  = (rand(rng) + 0.01, rand(rng) + 0.01)
        v  = (randn(rng, V3), randn(rng, V3))
        vb = (randn(rng, V3), randn(rng, V3))
        g  = (randn(rng, V3), randn(rng, V3))
        cb, cf = two_field_laws(μ)
        _, hb = after_kick(cb, m, v, g, vb)
        _, hf = after_kick(cf, m, v, g, vb)
        e_h = max(e_h, abs(sum(hb) - sum(hf)) / (kinetic_loss(m, m .* v, m .* v .* 0) + eps()))
        n_heat += sum(hb) > 0
    end
    @test e_h < 1e-10
    @test n_heat > 50                        # the comparison covers sliding nodes
end

@testset "Friction heat is Galilean invariant (Float32)" begin
    T  = Float32
    m  = (T(1), T(3))
    g  = (SVector{3, T}(2, 0, 0), SVector{3, T}(-1, 0, 0))
    v  = (SVector{3, T}(1, 2, 0), SVector{3, T}(0, 0, 0))          # approach 1, slip 2: sliding
    vb = (SVector{3, T}(0, 1.5, 0), SVector{3, T}(0, 0, 0))
    u  = SVector{3, T}(3000, -1000, 500)
    for c in (BardenhagenContact(μ = 0.1f0), FractureContact(μ_body = 0.1f0, split = false, dust = false))
        _, h0 = after_kick(c, m, v, g, vb)
        pn, h = after_kick(c, m, v .+ Ref(u), g, vb .+ Ref(u))
        @test eltype(h) === T && pn isa NTuple{2, SVector{3, T}}
        @test sum(h0) > 0
        @test abs(sum(h) - sum(h0)) < 1f-3 * sum(h0)
    end
end
