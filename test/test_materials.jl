# ---------------------------------------------------------------------------- #
#                               Material models                                #
# ---------------------------------------------------------------------------- #
# Physics checks on the level of one material point:
#   - stress is the derivative of the stored energy (no spurious energy sources)
#   - objectivity (rigid rotations produce no stress)
#   - EoS: analytic values, continuity, thermodynamic consistency of c and ∂p/∂e
#   - return mapping: consistency condition and closed-form solutions
#   - damage: explicit Weibull flaws (Benz & Asphaug), growth law, caps
#   - SolidMaterial: reference state, stress assembly, energy update (heat ≥ 0,
#     isentropic loops close, second order in Δt)

"Rotation matrix exp(skew(θ))."
function rotation(θ::SVector{3})
    K = @SMatrix [0 -θ[3] θ[2]; θ[3] 0 -θ[1]; -θ[2] θ[1] 0]
    return SMatrix{3, 3}(exp(Matrix(K)))
end

"Central finite difference of f along a direction: (f(x + h d) - f(x - h d)) / 2h."
fd(f, x, d, h) = (f(x + h * d) - f(x - h * d)) / 2h

kin(F, C; V0 = 1.0, m = 1.0, dt = 1e-7, dx = 1e-3) = S.Kinematics(M3(F), M3(C), V0, m, dt, dx)


# ---------------------------------------------------------------------------- #
#                           Simple hyperelastic laws                           #
# ---------------------------------------------------------------------------- #
@testset "LinearElastic / NeoHookean" begin
    E, ν, ρ = 2e9, 0.3, 1200.0
    λ, μ    = E * ν / ((1 + ν) * (1 - 2ν)), E / (2 * (1 + ν))
    rng     = Xoshiro(3)
    stress(mat, F) = first(material_model(mat, NoMaterialState(), F, zero(M3), 1.0, 1.0, 1e-6, 1.0))

    for Mat in (LinearElastic, NeoHookean)
        mat = Mat(E = E, ν = ν, ρ = ρ)
        @testset "$Mat" begin
            # Lamé parameters, P-wave speed, both constructors agree, ρ is required
            @test mat.λ ≈ λ && mat.μ ≈ μ
            @test soundspeed(mat, NoMaterialState()) ≈ sqrt((λ + 2μ) / ρ)
            @test Mat(λ = λ, μ = μ, ρ = ρ).c ≈ mat.c
            @test_throws ErrorException Mat(E = E, ν = ν)
            @test iszero(stress(mat, I3))                           # reference state is stress free

            # stress power: dW/dt = J σ : L  for  Ḟ = L F  (NeoHookean, exact)
            #               ∂W/∂F = σ                   (LinearElastic, small strain law)
            W(F) = S.strain_energy(mat, NoMaterialState(), F)
            err = 0.0
            for _ in 1:20
                F = I3 + 0.15 * M3(randn(rng, 3, 3))
                det(F) > 0.5 || continue
                L = M3(randn(rng, 3, 3))
                σ = stress(mat, F)
                if mat isa NeoHookean
                    lhs, rhs = fd(G -> W(G), F, L * F, 1e-6), det(F) * dot(σ, L)
                else
                    lhs, rhs = fd(G -> W(G), F, L, 1e-6), dot(σ, L)
                end
                err = max(err, abs(lhs - rhs) / (μ * norm(L)))
            end
            @test err < 1e-6
        end
    end

    # Objectivity of the finite-strain law: σ(R F) = R σ(F) Rᵀ, σ(R) = 0
    neo = NeoHookean(E = E, ν = ν, ρ = ρ)
    err = 0.0
    for _ in 1:20
        R = rotation(SVector{3}(2 .* randn(rng, 3)))
        F = I3 + 0.2 * M3(randn(rng, 3, 3))
        det(F) > 0.5 || continue
        err = max(err, relerr(stress(neo, R * F), R * stress(neo, F) * R'),
                       norm(stress(neo, R)) / μ)
    end
    @test err < 1e-10
end


# ---------------------------------------------------------------------------- #
#                             Equations of state                               #
# ---------------------------------------------------------------------------- #
@testset "Murnaghan EoS" begin
    ρ0, K0, n, η_lim = 2860.0, 26.7e9, 5.5, 0.9
    eos = MurnaghanEOS{Float64}(ρ0, K0, n, η_lim)
    st0 = init_state(eos)
    p(ρ, e = 0.0) = update_eos(eos, st0, ρ, e)[1].p
    c(ρ)          = update_eos(eos, st0, ρ, 0.0)[2]

    ηs = range(0.92, 1.4; length = 40)
    @test p(ρ0) == 0 && S.reference_soundspeed(eos) ≈ sqrt(K0 / ρ0) ≈ c(ρ0)
    @test maximum(η -> abs(p(η * ρ0) - K0 / n * (η^n - 1)), ηs) < 1e-6 * K0
    @test maximum(η -> abs(c(η * ρ0)^2 - fd(p, η * ρ0, 1.0, 1e-3)) / c(η * ρ0)^2, ηs) < 1e-6   # c² = dp/dρ
    @test p(1.1ρ0, 1e7) == p(1.1ρ0)                         # barotropic: p independent of e
    @test p(0.85ρ0) == 0 && c(0.85ρ0) ≈ c(η_lim * ρ0)        # tension cutoff
end

@testset "Tillotson EoS ($name)" for (name, eos) in (("iron", Iron(Float64).eos), ("basalt", Basalt(Float64).eos))
    st0 = init_state(eos)
    p(ρ, e)    = update_eos(eos, st0, ρ, e)[1].p
    c(ρ, e)    = update_eos(eos, st0, ρ, e)[2]
    dpde(ρ, e) = S.update_eos_dpde(eos, st0, ρ, e)[3]
    ρ0, A, B   = eos.ρ0, eos.A, eos.B
    Eiv, Ecv   = eos.Eiv, eos.Ecv

    # reference state and cold compression p = A μ + B μ²
    @test p(ρ0, 0.0) == 0
    @test c(ρ0, 0.0) ≈ sqrt(A / ρ0) ≈ S.reference_soundspeed(eos)
    @test maximum(μ -> abs(p((1 + μ) * ρ0, 0.0) - (A * μ + B * μ^2)) / A, 0:0.02:0.4) < 1e-12

    # Thermodynamic consistency in every regime:
    #   ∂p/∂e from update_eos_dpde = finite difference,   c² = ∂p/∂ρ + p/ρ² ∂p/∂e
    points = [(1.1ρ0, 1e6),                  # condensed
              (0.95ρ0, 0.5Eiv),              # cold expansion (condensed form)
              (0.9ρ0, 0.5 * (Eiv + Ecv)),    # hybrid
              (0.8ρ0, 2Ecv)]                 # hot expansion
    eos.ρiv > 0 && push!(points, (0.6ρ0, 0.5Eiv))  # vapor branch (ρ < ρiv)
    e_dpde = e_c = 0.0
    for (ρ, e) in points
        dpde_fd = fd(x -> p(ρ, x), e, 1.0, 1e-6 * e)
        dpdρ_fd = fd(x -> p(x, e), ρ, 1.0, 1e-7 * ρ)
        e_dpde  = max(e_dpde, abs(dpde(ρ, e) - dpde_fd) / abs(dpde_fd))
        e_c     = max(e_c, abs(c(ρ, e)^2 - (dpdρ_fd + p(ρ, e) / ρ^2 * dpde_fd)) / c(ρ, e)^2)
    end
    @test e_dpde < 1e-6
    @test e_c < 1e-5

    # continuity across ρ = ρ0 and across the hybrid region boundaries Eiv, Ecv
    jump(f, x, h) = abs(f(x + h) - f(x - h))
    @test maximum(e -> jump(ρ -> p(ρ, e), ρ0, 1e-9ρ0), (0.5Eiv, 0.5 * (Eiv + Ecv), 2Ecv)) < 1e-6 * A
    @test maximum(e -> jump(x -> p(0.9ρ0, x), e, 1e-6), (Eiv, Ecv)) < 1e-9 * A

    # the linearized energy correction p + ∂p/∂e Δe is second order in Δe
    ρ, e = 0.9ρ0, 0.5 * (Eiv + Ecv)
    st, _, k = S.update_eos_dpde(eos, st0, ρ, e)
    err(Δe) = abs(S.correct_eos_energy(eos, st, ρ, e + Δe, k, Δe).p - p(ρ, e + Δe))
    @test err(1e3) > 0 && 3 < err(2e3) / err(1e3) < 5
end


# ---------------------------------------------------------------------------- #
#                                  Elasticity                                  #
# ---------------------------------------------------------------------------- #
@testset "Elasticity" begin
    μ, dt = 30e9, 1e-6
    shear = @SMatrix [0.0 1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 0.0]
    spin  = @SMatrix [0.0 -1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 0.0]

    @testset "HypoElasticity (Jaumann rate)" begin
        el = HypoElasticity{Float64}(μ)
        st = init_state(el)
        γ̇  = 10.0
        s, _, G = S.elastic_trial(el, st, kin(I3, γ̇ * shear; dt))
        @test G == μ && s ≈ 2μ * dt * γ̇ * shear              # Δs = 2μ dev(D) Δt
        s, _, _ = S.elastic_trial(el, st, kin(I3, 5.0 * I3; dt))
        @test iszero(s)                                       # pure dilatation: no deviator

        # Rigid spin of a prestressed point: the stress is rotated, not changed
        s0 = 1e8 * M3(0.0, 1.0, 0.5, 1.0, -2.0, 0.0, 0.5, 0.0, 2.0)
        ω, n = 1e3, 1000                                      # total angle ω n dt = 1 rad
        st = S.HypoElasticState(s0)
        for _ in 1:n
            s, st, _ = S.elastic_trial(el, st, kin(I3, ω * spin; dt))
            st = S.consistent_elastic_state(el, st, s, kin(I3, ω * spin; dt))
        end
        R = rotation(SVector(0.0, 0.0, ω * n * dt))
        @test relerr(st.s, R * s0 * R') < 2e-3                # first order in ω dt
    end

    @testset "HyperElasticity (isochoric neo-Hooke)" begin
        el = HyperElasticity{Float64}(μ)
        st = init_state(el)
        γ  = 0.05
        F  = I3 + γ * @SMatrix [0.0 1.0 0.0; 0.0 0.0 0.0; 0.0 0.0 0.0]   # simple shear, det F = 1
        s, st_tr, _ = S.elastic_trial(el, st, kin(F, (F - I3) / dt; dt))
        b = F * F'
        @test s ≈ μ * (b - tr(b) / 3 * I3)                   # s = μ dev(b̄)
        s_vol, _, _ = S.elastic_trial(el, st, kin(1.05 * I3, (0.05 / dt) * I3; dt))
        @test norm(s_vol) < 1e-9 * μ                         # volumetric stretch: no deviator

        # after a plastic correction the elastic state keeps det b̄ₑ = 1, dev(b̄ₑ) = J s / μ
        s_pl  = 0.6 * s
        st_pl = S.consistent_elastic_state(el, st_tr, s_pl, kin(F, zero(M3); dt))
        @test det(st_pl.bbar_e) ≈ 1 atol = 1e-12
        @test st_pl.bbar_e - tr(st_pl.bbar_e) / 3 * I3 ≈ s_pl / μ
    end
end


# ---------------------------------------------------------------------------- #
#                                  Plasticity                                  #
# ---------------------------------------------------------------------------- #
@testset "J2 plasticity (radial return)" begin
    μ, σ_Y = 105e9, 2.5e8
    R      = sqrt(2 / 3) * σ_Y                         # radius of the yield surface ‖s‖
    dir    = M3(3.0, 1.0, 0.5, 1.0, -1.0, 2.0, 0.5, 2.0, -2.0)
    dir    = dir / norm(dir)
    ctx    = S.ConstitutiveContext(kin(I3, zero(M3)))
    rmap(pl, st, s) = S.return_map(pl, st, s, μ, ctx)

    # inside the yield surface: nothing changes
    pl = J2Plasticity(σ_y0 = σ_Y, H = 1e9)
    st = init_state(pl)
    @test all(x -> rmap(pl, st, x * R * dir) == (x * R * dir, st), (0.0, 0.5, 0.999))

    # outside: back onto the (hardened) surface along the trial direction, closed form for α
    e_cons = e_dir = e_alpha = 0.0
    for H in (0.0, 1e9, 5e10), x in (1.01, 2.0, 5.0)
        pl = J2Plasticity(σ_y0 = σ_Y, H = H)
        s_tr = x * R * dir
        s, st_new = rmap(pl, init_state(pl), s_tr)
        α = st_new.eps_p
        e_cons  = max(e_cons, abs(norm(s) - sqrt(2 / 3) * (σ_Y + H * α)) / R)      # f(s, α) = 0
        e_dir   = max(e_dir, norm(s / norm(s) - dir))
        e_alpha = max(e_alpha, abs(α - sqrt(2 / 3) * (norm(s_tr) - R) / (2μ + 2H / 3)) / α)
    end
    @test e_cons < 1e-12 && e_dir < 1e-12 && e_alpha < 1e-12

    # hardening is remembered: elastic once α has raised the yield stress enough
    pl = J2Plasticity(σ_y0 = σ_Y, H = 1e10)
    st_hard = S.J2PlasticState(σ_Y / 1e10)                  # σ_y = 2 σ_Y
    @test rmap(pl, st_hard, 1.5R * dir) == (1.5R * dir, st_hard)

    # proportional loading is path independent (one step = two steps), and the
    # returned state is converged (returning it again changes nothing)
    pl = J2Plasticity(σ_y0 = σ_Y, H = 2e10)
    s_1, st_1 = rmap(pl, init_state(pl), 3.5R * dir)
    s_a, st_a = rmap(pl, init_state(pl), 2.0R * dir)
    s_2, st_2 = rmap(pl, st_a, s_a + 1.5R * dir)
    @test relerr(s_2, s_1) < 1e-12 && abs(st_2.eps_p - st_1.eps_p) < 1e-12 * st_1.eps_p
    @test relerr(first(rmap(pl, st_1, s_1)), s_1) < 1e-10

    # mixed precision: Float64 parameters, Float32 kinematics -> computed in Float32,
    # the state keeps its own type (the particle arrays store it)
    k32  = S.Kinematics(one(SMatrix{3, 3, Float32, 9}), zero(SMatrix{3, 3, Float32, 9}), 1f0, 1f0, 1f-7, 1f-3)
    s32  = SMatrix{3, 3, Float32, 9}(2R * dir)
    s, st = @inferred S.return_map(J2Plasticity(σ_y0 = σ_Y, H = 1e9), S.J2PlasticState(0.0), s32, Float32(μ),
                                   S.ConstitutiveContext(k32))
    @test eltype(s) === Float32 && st isa S.J2PlasticState{Float64} && st.eps_p > 0
end


@testset "YieldPlasticity: Lundborg-Yan, dilatant flow (Yan et al. 2026)" begin
    μ, K, ρ = 2.31e10, 2.53e10, 2700.0
    Y0, Ym, μi, μd, qψ = 90e6, 1.5e9, 1.5, 0.8, 0.256
    pl  = LundborgPlasticity(; Y0, Ym, μi, μd, qψ, εv_max = Inf)     # flow law without cap
    ctx(p; D = 0.0, e = 0.0) = (p = p, e = e, K = K, ρ = ρ, D = D)
    Ys(pl, p, D = 0.0) = S.yield_strength(pl.strength, p, 0.0, D, 1.0)[1:2]     # (Y, ∂Y/∂p)
    τ_of(s) = norm(s) / sqrt(2)
    dir = M3(1.0, 0.3, 0.2, 0.3, -0.5, 0.4, 0.2, 0.4, -0.5)      # symmetric, trace free
    dir = dir / τ_of(dir)                                         # τ(dir) = 1
    PS  = S.PlasticState

    # composition of the preset
    @test pl.strength isa LundborgYanStrength && pl.flow isa DilatantFlow && pl.softening isa NoSoftening
    @test !S.damage_degrades_deviator(pl)
    @test S.damage_degrades_deviator(LundborgPlasticity(; Y0, Ym, μi, μd, degrade_deviator = true))
    @test LundborgPlasticity(; Y0, Ym, μi, μd).flow isa RadialReturn                 # qψ = 0

    # yield strength Y(p, D): cohesion, limit Ym, tensile apex, damaged branch, slope ∂Y/∂p
    p_t = -Y0 * (Ym - Y0) / (μi * Ym)
    @test Ys(pl, 0.0)[1] == Y0
    @test Ys(pl, 1e14)[1] ≈ Ym rtol = 1e-3
    @test abs(Ys(pl, p_t * (1 - 1e-9))[1]) < 1e-6 * Y0 && Ys(pl, 2p_t) == (0.0, 0.0)
    @test Ys(pl, 3e8, 1.0)[1] ≈ μd * 3e8 / (1 + μd * 3e8 / Ym) && Ys(pl, -1e8, 1.0) == (0.0, 0.0)
    @test Ys(LundborgPlasticity(; Y0, Ym = Inf, μi, μd), 2e8)[1] ≈ Y0 + μi * 2e8    # Drucker-Prager
    @test maximum(Iterators.product((-2e7, 0.5e8, 3e8, 2e9), (0.0, 0.3, 1.0))) do (p, D)
        abs(fd(q -> Ys(pl, q, D)[1], p, 1.0, 1e2) - Ys(pl, p, D)[2]) / μi
    end < 1e-6

    # damaged never stronger than intact: Y ≤ Y_i
    strong_d = LundborgPlasticity(; Y0, Ym, μi = 0.5, μd = 2.0)
    @test Ys(strong_d, 5e8, 1.0) == Ys(strong_d, 5e8, 0.0)

    # inside the yield surface: nothing changes
    st0 = init_state(pl)
    @test all(x -> S.return_map(pl, st0, x * Y0 * dir, μ, ctx(0.0)) == (x * Y0 * dir, st0), (0.0, 0.5, 0.999))

    # outside: on the surface at the corrected pressure p* + K qψ Δλ (Eq. 5), along s*,
    # plastic strains of Eq. (6), heat ≥ 0
    e_cons = e_dir = e_strain = 0.0
    heat_ok = true
    for p in (-5e7, 0.0, 1e8, 1e9), D in (0.0, 0.5, 1.0), x in (1.01, 3.0, 30.0)
        τ_tr = x * max(Ys(pl, p, D)[1], 1e6)
        s, st = S.return_map(pl, st0, τ_tr * dir, μ, ctx(p; D))
        Δλ = (τ_tr - τ_of(s)) / μ
        qe = p > 0 ? qψ : 0.0                                    # no dilatancy without compression
        e_cons   = max(e_cons, abs(τ_of(s) - Ys(pl, p + K * qe * Δλ, D)[1]) / τ_tr)
        e_dir    = iszero(s) ? e_dir : max(e_dir, norm(s / τ_of(s) - dir))   # s = 0: rubble in tension
        e_strain = max(e_strain, abs(st.eps_v - qe * Δλ) / Δλ,
                       abs(st.eps_p - Δλ * sqrt(1 / 3 + 2 / 9 * qe^2)) / Δλ)
        heat_ok &= st.Q >= 0
    end
    @test e_cons < 1e-12 && e_dir < 1e-12 && e_strain < 1e-12 && heat_ok

    # linear surface (Ym = Inf, intact): the closed form of the paper is exact,
    # Δλ = f(σ*) / (G + K qψ ∂Y/∂p)
    dp = LundborgPlasticity(; Y0, Ym = Inf, μi, μd, qψ)
    s, _ = S.return_map(dp, st0, 5Y0 * dir, μ, ctx(1e8))
    @test (5Y0 - τ_of(s)) / μ ≈ (5Y0 - Y0 - μi * 1e8) / (μ + K * qψ * μi) rtol = 1e-12

    # no friction, no dilatancy: the same as J2 with σ_y = √3 Y0 (one convention for Y)
    vm = LundborgPlasticity(; Y0, Ym, μi = 0.0, μd = 0.0)
    j2 = J2Plasticity(σ_y0 = sqrt(3) * Y0)
    s_l, _ = S.return_map(vm, st0, 4Y0 * dir, μ, ctx(3e8))
    s_j, _ = S.return_map(j2, init_state(j2), 4Y0 * dir, μ, ctx(3e8))
    @test relerr(s_l, s_j) < 1e-12

    # thermal softening with plastic heat: half of the melting heat halves the strength
    soft = LundborgPlasticity(; Y0, Ym, μi, μd, Q_melt = 1e6)
    @test soft.softening isa PlasticHeatSoftening
    s_h, _ = S.return_map(soft, PS(0.0, 0.0, 5e5), 3Y0 * dir, μ, ctx(0.0))
    s_m, _ = S.return_map(soft, PS(0.0, 0.0, 2e6), 3Y0 * dir, μ, ctx(0.0))
    @test τ_of(s_h) ≈ Y0 / 2 rtol = 1e-12
    @test iszero(s_m)

    # no bulking in tension / at p = 0 (fragment cloud, Y = 0, full return every step):
    # otherwise ε_v grows with every step of shear noise, J_p ρ > ρ0 at fixed J and the
    # EoS creates pressure out of nothing (runaway of PolyPIC impact runs)
    for D in (0.0, 1.0), p in (-1e8, 0.0)
        _, st_t = S.return_map(pl, st0, 30Y0 * dir, μ, ctx(p; D))
        @test st_t.eps_v == 0 && st_t.eps_p > 0
    end

    # dilatancy cap: no further plastic volume strain once ε_v^p = εv_max
    cap = LundborgPlasticity(; Y0, Ym, μi, μd, qψ, εv_max = 0.01)
    _, st_c = S.return_map(cap, PS(0.0, 0.01, 0.0), 3Y0 * dir, μ, ctx(1e8))
    _, st_u = S.return_map(cap, PS(0.0, 0.0099, 0.0), 30Y0 * dir, μ, ctx(1e8))
    @test st_c.eps_v == 0.01 && isapprox(st_u.eps_v, 0.01; rtol = 1e-12) && st_c.eps_p > 0
    @test LundborgPlasticity(; Y0, Ym, μi, μd, qψ).flow.εv_max ≈ log(1.25)   # default cap

    # the step that reaches the cap is split: up to Δλ_c the pressure rises by K qψ Δλ,
    # beyond it the flow is isochoric. On the surface at p* + K (εv_max - εv_n) and
    # εp = β Δλ_c + β0 (Δλ - Δλ_c)
    s_s, st_s = S.return_map(cap, PS(0.0, 0.0099, 0.0), 30Y0 * dir, μ, ctx(1e8))
    Δλ  = (30Y0 - τ_of(s_s)) / μ
    Δλc = (0.01 - 0.0099) / qψ
    @test Δλ > Δλc
    @test τ_of(s_s) ≈ Ys(cap, 1e8 + K * 1e-4)[1] rtol = 1e-10
    @test st_s.eps_p ≈ sqrt(1 / 3 + 2 / 9 * qψ^2) * Δλc + sqrt(1 / 3) * (Δλ - Δλc) rtol = 1e-10

    # pressure cutoff (Collins 2014): qψ (1 - p/p_lim), none above p_lim
    pl_lim = LundborgPlasticity(; Y0, Ym, μi, μd, qψ, εv_max = Inf, p_lim = 4e8)
    _, st_h = S.return_map(pl_lim, st0, 30Y0 * dir, μ, ctx(2e8))
    _, st_a = S.return_map(pl_lim, st0, 30Y0 * dir, μ, ctx(5e8))
    @test st_h.eps_v > 0 && st_a.eps_v == 0
    @test S.dilatancy(pl_lim.flow, st0, 2e8, 1.0, Float64) ≈ qψ / 2
    # molten (θ = 0): no bulking
    @test S.dilatancy(pl.flow, st0, 2e8, 0.0, Float64) == 0

    # isochoric shear of one particle with the default cap: J_p and p stay bounded
    # (without the cap: J_p = 12.7, p = 4300 GPa at γ = 10)
    let st = st0, s = zero(M3), pd = LundborgPlasticity(; Y0, Ym, μi, μd, qψ), γ̇ = 1e-3
        for _ in 1:10_000                                  # γ = 10
            p = 1e8 + K * st.eps_v                         # EoS of the matrix ρ_e = J_p ρ
            s, st = S.return_map(pd, st, s + 2μ * γ̇ * M3(0, 0.5, 0, 0.5, 0, 0, 0, 0, 0), μ, ctx(p))
        end
        @test st.eps_v ≈ log(1.25) rtol = 1e-12
    end

    # constructors: precision from the strength parameters, invalid parameters fail early
    p32 = LundborgPlasticity(; Y0 = 1f6, Ym = 1f9, μi = 1.5f0, μd = 0.8f0, qψ = 0.2)
    @test p32.strength isa LundborgYanStrength{Float32} && p32.flow isa DilatantFlow{Float32}
    @test init_state(p32) isa PS{Float32}
    @test_throws ArgumentError LundborgPlasticity(; Y0 = 2e9, Ym = 1e9, μi, μd)
    @test_throws ArgumentError LundborgPlasticity(; Y0, Ym, μi, μd, qψ = -0.1)

    # mixed precision: Float64 parameters and state, Float32 kinematics -> Float32 stress
    ctx32 = (p = 1f8, e = 0f0, K = Float32(K), ρ = Float32(ρ), D = 0.2f0)
    s, st = @inferred S.return_map(pl, st0, SMatrix{3, 3, Float32, 9}(5Y0 * dir), Float32(μ), ctx32)
    @test eltype(s) === Float32 && st isa PS{Float64} && st.eps_v > 0
end


@testset "YieldPlasticity: Collins (miluphcuda), radial return" begin
    μ, ρ = 2.27e10, 2700.0
    Y0, Ym, μi, μd, Y0d, e_melt = 1e6, 3.5e9, 1.5, 0.6, 2e5, 3.4e6
    pl  = CollinsPlasticity(; Y0, Ym, μi, μd, Y0d, e_melt)
    ctx(p; D = 0.0, e = 0.0) = (p = p, e = e, K = 2.67e10, ρ = ρ, D = D)
    Yc(p, D, θ) = S.yield_strength(pl.strength, p, 0.0, D, θ)
    τ_of(s) = norm(s) / sqrt(2)
    dir = M3(1.0, 0.3, 0.2, 0.3, -0.5, 0.4, 0.2, 0.4, -0.5)
    dir = dir / τ_of(dir)
    st0 = init_state(pl)

    @test pl.strength isa CollinsStrength && pl.flow isa RadialReturn && pl.softening isa EnergySoftening
    @test !S.damage_degrades_deviator(pl)

    # Independent transcription of COLLINS_PLASTICITY (+ INCLUDE_MELT_ENERGY, FRAGMENTATION)
    # from miluphcuda src/plasticity.cu
    function miluph_y(p, damage, e)
        y_i = Y0
        p > 0 && (y_i += μi * p / (1 + μi * p / (Ym - Y0)))
        if e >= e_melt
            y_i = 0.0
        elseif e > 0
            y_i *= 1 - e / e_melt
        end
        y_d = p > 0 ? Y0d + μd * p : (p > -Y0d ? Y0d + p : 0.0)
        y_d = max(y_d, 0.0)
        y = (1 - damage) * y_i + damage * y_d
        return min(y, y_i)
    end
    θ(e) = S.softening_factor(pl.softening, st0, ctx(0.0; e), Float64)
    worst = 0.0
    for p in (-5e6, -1e5, 0.0, 1e7, 1e9, 1e11), D in (0.0, 0.3, 1.0), e in (-1e3, 0.0, 1e6, 5e6)
        worst = max(worst, abs(Yc(p, D, θ(e))[1] - miluph_y(p, D, e)) / Y0)
    end
    @test worst < 1e-12
    @test maximum(Iterators.product((-1e5, 3e8, 2e9), (0.0, 0.4, 1.0))) do (p, D)
        abs(fd(q -> Yc(q, D, 1.0)[1], p, 1.0, 1e2) - Yc(p, D, 1.0)[2]) / μi
    end < 1e-6
    @test Yc(1e8, 0.5, 1.0)[3] == 0                                  # no hardening

    # radial return: S ← (Y/√J2) S like miluphcuda (mises_f), pressure untouched,
    # equivalent plastic strain (1 - f) √(3 J2) / (3G)
    for (p, D, e) in ((1e8, 0.0, 0.0), (5e8, 0.7, 1e6), (-1e5, 1.0, 0.0))
        s_tr = 50Y0 * dir
        s, st = S.return_map(pl, st0, s_tr, μ, ctx(p; D, e))
        f = min(miluph_y(p, D, e) / τ_of(s_tr), 1.0)
        @test relerr(s, f * s_tr) < 1e-12
        @test st.eps_p ≈ (1 - f) * sqrt(3) * τ_of(s_tr) / (3μ) rtol = 1e-12
        @test st.eps_v == 0 && st.Q >= 0
    end

    # Collins strength with the dilatant flow of Yan et al.: on the surface at p* + K qψ Δλ
    cd = CollinsPlasticity(; Y0, Ym, μi, μd, flow = DilatantFlow(qψ = 0.2))
    s, st = S.return_map(cd, init_state(cd), 400Y0 * dir, μ, ctx(1e8))
    Δλ = (400Y0 - τ_of(s)) / μ
    @test τ_of(s) ≈ S.yield_strength(cd.strength, 1e8 + 2.67e10 * 0.2 * Δλ, 0.0, 0.0, 1.0)[1] rtol = 1e-12
    @test st.eps_v ≈ 0.2 * Δλ

    # Basalt preset (miluphcuda example config), both precisions
    @test Basalt(Float32; plasticity = CollinsPlasticity).plasticity.strength isa CollinsStrength{Float32}
    @test_throws ArgumentError Basalt(Float64; plasticity = J2Plasticity)       # no basalt preset

    # Negative-pressure cap: independent transcription of the block after y = min(y, y_i)
    # in miluphcuda src/plasticity.cu (p_t = max(cohesion_damaged, tensile_pressure_limit))
    function miluph_p(p, damage, p_t)
        p < -p_t || return p
        return (1 - damage) * p > -p_t ? -p_t : (1 - damage) * p
    end
    dmg = GradyKipp95Damage{Float64}(E = 53.1e9, m = 8.5, k = 3.0e39)
    gk(D) = S.GradyKipp95State(D, Int32(1), Int32(0))
    worst = 0.0
    for p_lim in (0.0, 1e6), D in (0.0, 0.3, 0.9), p in (-1e9, -3e6, -1.5e5, -1e3, 0.0, 1e8)
        plc = CollinsPlasticity(; Y0, Ym, μi, μd, Y0d, tensile_pressure_limit = p_lim)
        p_t = max(Y0d, p_lim)
        worst = max(worst, abs(S.acting_pressure(plc, dmg, gk(D), p) - miluph_p(p, D, p_t)) / 1e6)
    end
    @test worst < 1e-12
    # replaces (does not add to) the Grady-Kipp degradation: with Y0d = 0 and no limit it IS
    # the (1 - D) p of the damage model, fractured particles carry no tension
    pl0 = CollinsPlasticity(; Y0, Ym, μi, μd)
    for D in (0.0, 0.5, 0.995, 1.0), p in (-1e8, 1e8)
        @test S.acting_pressure(pl0, dmg, gk(D), p) == S.degrade_pressure(dmg, gk(D), p)
    end
    # fractured (D_act ≥ D_frac) counts as D = 1: the residual tension -p_t remains
    @test S.acting_pressure(pl, dmg, gk(0.995), -1e9) == -Y0d
    @test S.acting_pressure(pl, NoDamage(), S.NullState(), -1e9) == -1e9       # no damage: no cap
    # other strengths keep the degradation of the damage model
    @test S.acting_pressure(LundborgPlasticity(; Y0, Ym, μi, μd), dmg, gk(0.5), -4.0) == -2.0
    @test S.acting_pressure(NullPlasticity(), dmg, gk(0.5), -4.0) == -2.0
    # the yield surface does not see the difference to the raw pressure (Y_d = 0, Y_i = Y0)
    @test all(D -> Yc(-1e9, D, 1.0)[1] == Yc(S.acting_pressure(pl, dmg, gk(D), -1e9), D, 1.0)[1], (0.3, 0.9))

    # constructors: precision from Y0, Ym, μi; invalid parameters fail early
    p32 = CollinsPlasticity(; Y0 = 1f5, Ym = 1.5f9, μi = 1.5f0, μd = 0.8, e_melt = 3.4e6)
    @test p32.strength isa CollinsStrength{Float32} && p32.softening isa EnergySoftening{Float32}
    @test CollinsPlasticity(; Y0, Ym, μi).softening isa NoSoftening
    @test_throws ArgumentError CollinsStrength(; Y0 = 2Ym, Ym, μi)
    @test_throws ArgumentError CollinsStrength(; Y0, Ym, μi = -1.0)
    @test_throws ArgumentError CollinsStrength(; Y0, Ym, μi, Y0d = -1.0)
    @test_throws ArgumentError CollinsStrength(; Y0, Ym, μi, tensile_pressure_limit = -1e6)
end


# A strength that depends on p AND εp (hardening Drucker-Prager), only defined here:
# the generic return map has to handle both derivatives at once.
struct HardeningDP <: S.AbstractStrength{Float64}
    Y0::Float64
    μ::Float64
    h::Float64
end
S.yield_strength(s::HardeningDP, p::T, εp::T, D::T, θ::T) where {T} =
    ((s.Y0 + s.μ * p) * (1 + s.h * εp), s.μ * (1 + s.h * εp), (s.Y0 + s.μ * p) * s.h)

@testset "YieldPlasticity: generic return map (p- and εp-dependent strength)" begin
    μ, K, qψ = 2.0e10, 3.0e10, 0.3
    τ_of(s) = norm(s) / sqrt(2)
    dir = M3(1.0, 0.3, 0.2, 0.3, -0.5, 0.4, 0.2, 0.4, -0.5)
    dir = dir / τ_of(dir)
    ctx = (p = 1e8, e = 0.0, K = K, ρ = 2700.0, D = 0.0)
    β   = sqrt(1 / 3 + 2 / 9 * qψ^2)
    worst = 0.0
    for flow in (RadialReturn(), DilatantFlow(qψ = qψ)), h in (0.0, 50.0, -20.0), εp_n in (0.0, 0.01), x in (1.1, 5.0, 50.0)
        str = HardeningDP(5e7, 0.6, h)
        pl  = YieldPlasticity(str; flow)
        q   = flow isa DilatantFlow ? qψ : 0.0
        b   = flow isa DilatantFlow ? β : 1 / sqrt(3)
        st0 = S.PlasticState(εp_n)
        τ_tr = x * first(S.yield_strength(str, 1e8, εp_n, 0.0, 1.0))
        s, st = S.return_map(pl, st0, τ_tr * dir, μ, ctx)
        Δλ = (τ_tr - τ_of(s)) / μ
        Y  = first(S.yield_strength(str, 1e8 + K * q * Δλ, εp_n + b * Δλ, 0.0, 1.0))
        worst = max(worst, abs(τ_of(s) - max(Y, 0.0)) / τ_tr, abs(st.eps_p - εp_n - b * Δλ) / (b * Δλ))
    end
    @test worst < 1e-10
end


# ---------------------------------------------------------------------------- #
#                         Damage and artificial viscosity                      #
# ---------------------------------------------------------------------------- #
@testset "Grady-Kipp damage (Benz & Asphaug 1995)" begin
    dm  = GradyKipp95Damage{Float64}(E = 53.1e9, m = 8.5, k = 3.0e39)   # basalt
    V   = 4 / 3 * π * 0.03^3
    n_p = 1000
    k(dt) = kin(I3, zero(M3); V0 = V / n_p, m = 2700.0 * V / n_p, dt = dt)
    c = 5000.0

    # Explicit Weibull flaws: flaw j has ε_j = (j / kV)^(1/m) and
    # belongs to a random particle, until every particle has at least one flaw
    dm_b, states = S.init_states(dm, Xoshiro(1), n_p, V)
    flaws  = Float64.(dm_b.flaws)
    N      = length(flaws)
    kV     = dm.k * V
    own(st) = flaws[st.first_flaw:st.first_flaw + st.n_flaws - 1]
    @test all(st -> st.D == 0 && st.n_flaws >= 1, states)
    @test states[1].first_flaw == 1 && sum(st -> st.n_flaws, states) == N           # CSR: no gaps,
    @test all(i -> states[i + 1].first_flaw == states[i].first_flaw + states[i].n_flaws, 1:n_p - 1)  # no overlap
    @test all(st -> issorted(own(st)), states)
    @test sort(flaws) ≈ ((1:N) ./ kV) .^ (1 / dm.m) rtol = 1e-6                     # Weibull thresholds
    @test minimum(flaws) ≈ kV^(-1 / dm.m) rtol = 1e-6                               # weakest flaw of the body
    @test 0.5 * n_p * log(n_p) < N < 3 * n_p * log(n_p)                              # coupon collector ≈ n_p ln n_p
    @test S.init_states(dm, Xoshiro(1), n_p, V)[1].flaws == dm_b.flaws               # reproducible
    @test_throws ErrorException init_state(dm, Xoshiro(1), n_p, V)                   # no per-particle sampling

    # Growth law with three known flaws
    dmf = GradyKipp95Damage{Float64}(E = 53.1e9, m = 8.5, k = 3.0e39, flaws = Float32[1e-4, 2e-4, 4e-4])
    st  = S.GradyKipp95State(0.0, Int32(1), Int32(3))
    upd(st, p, dt) = S.update_damage(dmf, st, zero(M3), 0.0, (p = p, kin = k(dt), c = c, c0 = c))
    @test upd(st, 1e9, 1e-7) == st                                  # compression: no growth
    @test upd(st, -0.9e-4 * dmf.E, 1e-7) == st                      # below the weakest flaw
    @test upd(S.init_state(dmf), -1e-2 * dmf.E, 1.0).D == 0         # flawless particle

    # tension with ε = 2.5e-4: two active flaws, dD^⅓/dt = n_act c_g / R_s, D <= n_act / n_f
    p_t = -2.5e-4 * dmf.E
    R_s = dmf.rs_factor * k(1.0).dx                                 # growth length rs_factor dx
    @test cbrt(upd(st, p_t, 1e-11).D) ≈ 1e-11 * 2 * 0.4c / R_s
    st_max = upd(st, p_t, 1.0)
    @test st_max.D ≈ 2 / 3
    @test upd(st_max, -0.5e-4 * dmf.E, 1.0) == st_max                # damage never heals
    @test upd(st_max, -1e-3 * dmf.E, 1.0).D == 1                     # all flaws active: destroyed

    # crack strain from the damaged/undegraded stress: compression suppresses crack growth
    # via p / (1 - D_act), while tension uses p directly.
    st_h  = S.GradyKipp95State(0.5, Int32(1), Int32(3))
    s_dev = 0.9e-4 * dmf.E * M3(1, 0, 0, 0, -0.5, 0, 0, 0, -0.5)    # σ_max = 0.9e-4 E
    @test S.update_damage(dmf, st_h, s_dev, 0.0, (p = 0.0, kin = k(1e-7), c = c, c0 = c)) == st_h
    @test S.update_damage(dmf, st_h, 1.2 * s_dev, 0.0, (p = 0.0, kin = k(1e-7), c = c, c0 = c)).D > 0.5
    s_comp = 1.5e-4 * dmf.E * M3(1, 0, 0, 0, -0.5, 0, 0, 0, -0.5)   # max_eig(s) = 1.5e-4 E
    p_comp = 0.4e-4 * dmf.E                                         # undamaged: 1.1e-4 E > ε_1; at D_act=0.5: 0.7e-4 E < ε_1
    @test S.update_damage(dmf, st, s_comp, 0.0, (p = p_comp, kin = k(1e-7), c = c, c0 = c)).D > 0
    @test S.update_damage(dmf, st_h, s_comp, 0.0, (p = p_comp, kin = k(1e-7), c = c, c0 = c)) == st_h
    st_full = S.GradyKipp95State(0.5, 1.0, Int32(1), Int32(3))
    st_full_upd = S.update_damage(dmf, st_full, s_comp, 0.0, (p = p_comp, kin = k(1e-7), c = c, c0 = c))
    @test isfinite(st_full_upd.D) && st_full_upd.D == 0.5

    # delayed response: the strength sees the acting damage D_act, export / contact see D
    st_lag = S.GradyKipp95State(0.9, 0.3, Int32(1), Int32(3))
    @test S.damage_variable(st_lag) == 0.9 && S.strength_damage(st_lag) == 0.3
    @test S.strength_damage(S.ShearDamageState(0.4)) == 0.4 && S.strength_damage(S.NullState()) == 0

    # delayed damage: dD_act/dt = (1 - exp(-a (D - D_act))) / τ, τ = max(tau_c, min_cells dx / c)
    delayed(; kw...) = GradyKipp95Damage{Float64}(; E = 53.1e9, m = 8.5, k = 3.0e39, kw...)
    dx, tau = k(1.0).dx, 1e-3                                        # tau >> dx / c: lower bound inactive
    dmd = delayed(tau_c = tau)
    follow(dm, D_act, D, dt) = S.delayed_damage(dm, D_act, D, k(dt), c)
    @test follow(dm, 0.2, 0.7, 1e-9) == 0.7                          # tau_c = 0: immediate
    rate(Δ) = (follow(dmd, 0.9 - Δ, 0.9, 1e-6tau) - (0.9 - Δ)) / 1e-6tau
    @test all(Δ -> isapprox(rate(Δ), (1 - exp(-10Δ)) / tau; rtol = 1e-4), (0.01, 0.1, 0.5, 0.9))
    @test all(dt -> follow(dmd, 0.0, 1.0, dt) <= dt / tau, tau .* (0.01, 0.1, 0.5, 1.0))   # bounded rate
    @test foldl((D_act, _) -> follow(dmd, D_act, 1.0, tau / 50), 1:50; init = 0.0) ≈
          follow(dmd, 0.0, 1.0, tau)                                 # independent of the time step
    @test 0.99 < follow(dmd, 0.0, 1.0, 1.25tau) < 1 && follow(dmd, 0.0, 1.0, 1.0) == 1    # no overshoot
    @test follow(dmd, 0.3, 0.9, 0.0) == 0.3                          # dt = 0 (stress export): unchanged
    # lower bound: a cell needs at least the crack crossing time dx / c_g; also without tau_c
    @test follow(delayed(min_cells = 2.5), 0.0, 1.0, 1e-7) == follow(delayed(tau_c = 2.5dx / c), 0.0, 1.0, 1e-7)
    @test delayed(tau_c = tau).min_cells == 2.5 && delayed().min_cells == 0
    # ... with the wave speed of the intact material, not the one of the damaged particle
    dmc = GradyKipp95Damage{Float64}(E = 53.1e9, m = 8.5, k = 3.0e39, min_cells = 2.5, flaws = Float32[1e-4])
    acting(c_loc) = S.update_damage(dmc, S.GradyKipp95State(1.0, 0.2, Int32(1), Int32(1)), zero(M3), 0.0,
                                    (p = 0.0, kin = k(1e-7), c = c_loc, c0 = c)).D_act
    @test 0.2 < acting(c) < 1 && acting(0.6c) == acting(c)
    @test follow(delayed(tau_c = 1e-12), 0.0, 1.0, 1e-7) == follow(delayed(tau_c = 2.5dx / c), 0.0, 1.0, 1e-7)
    @test upd(S.GradyKipp95State(0.0, Int32(1), Int32(3)), -1e-3 * dmf.E, 1.0).D_act == 1
    @test_throws ArgumentError delayed(tau_c = -1.0)
    @test_throws ArgumentError delayed(a = 0.0)

    st_d = S.GradyKipp95State(0.25, Int32(1), Int32(3))
    @test S.degradation(dm, st_d) == 0.75
    @test S.degrade_pressure(dm, st_d, -4.0) == -3.0 && S.degrade_pressure(dm, st_d, 4.0) == 4.0

    # fractured (D_act ≥ D_frac): no tension at all, compression still transmitted
    st_f = S.GradyKipp95State(0.995, Int32(1), Int32(3))
    @test S.degrade_pressure(dm, st_f, -4.0) == 0 && S.degrade_pressure(dm, st_f, 4.0) == 4.0
    dmy = YanGradyKippDamage{Float64}(E = 53.1e9, m = 8.5, k = 3.0e39)
    @test S.degrade_pressure(dmy, S.YanGradyKippState(0.25, 0.25, 1e-4, 1.0, 10.0), -4.0) == -3.0
    @test S.degrade_pressure(dmy, S.YanGradyKippState(0.995, 0.995, 1e-4, 1.0, 10.0), -4.0) == 0
    @test S.degrade_pressure(dmy, S.YanGradyKippState(0.995, 0.995, 1e-4, 1.0, 10.0), 4.0) == 4.0

    # analytic largest eigenvalue = LAPACK
    rng = Xoshiro(5)
    @test maximum(1:100) do _
        A = M3(randn(rng, 3, 3)); A = A + A'
        abs(S.max_principal_stress(A) - maximum(eigvals(Symmetric(Matrix(A))))) / norm(A)
    end < 1e-10
end

@testset "Grady-Kipp damage (Benz & Asphaug 1994)" begin
    dm  = GradyKipp94Damage{Float64}(E = 53.1e9, m = 8.5, k = 3.0e39)   # basalt, stretch = 10
    m   = dm.m
    V   = 4 / 3 * π * 0.03^3
    n_p = 1000
    k(dt) = kin(I3, zero(M3); V0 = V / n_p, m = 2700.0 * V / n_p, dt = dt)
    c   = 5000.0
    C_A = 8π / ((m + 1) * (m + 2) * (m + 3))                 # A = C_A k  (α = c_g^3 A, Eq. 20)

    # Explicit flaws, Eq. (23), (24), (26), (27): ε_i = ε_min p_i^(1/m_o), p_i ∈ 1..N,
    # stretched to ε_max / ε_min = 10, i.e. m_o = ln N / ln 10 = 3 < m
    dm_b, states = S.init_states(dm, Xoshiro(1), n_p, V)
    ε_min = (dm.k * V)^(-1 / m)
    m_o   = log(n_p) / log(10)
    ε     = [Float64(st.ε_th) for st in states]
    p     = (ε ./ ε_min) .^ m_o
    @test all(st -> st.D == 0 && st.D_act == 0, states)
    @test dm_b.ε_max ≈ 10ε_min rtol = 1e-12                                     # stretch
    @test maximum(abs.(p .- round.(p))) < 1e-6                                 # p_i integer
    @test all(q -> 1 - 1e-9 <= q <= n_p + 1e-6, p)                             # p_i ∈ 1..N
    @test abs(sum(p) / n_p - (n_p + 1) / 2) < 0.1n_p                           # uniform p_i
    @test S.init_states(dm, Xoshiro(1), n_p, V)[2] == states                    # reproducible
    @test_throws ErrorException init_state(dm, Xoshiro(1), n_p, V)              # ε_max belongs to the body

    # Implicit flaws, Eq. (28)-(31): explicit + implicit = Weibull at the threshold of
    # every particle, k_i ε_i^m V + (ε_i / ε_min)^m_o = k V ε_i^m, and k_i >= 0
    k_i = [exp(Float64(st.logA)) / C_A for st in states]
    @test all(>=(0), k_i)
    @test maximum(eachindex(states)) do i
        abs(k_i[i] * ε[i]^m * V + p[i] - dm.k * V * ε[i]^m) / (dm.k * V * ε[i]^m)
    end < 1e-9
    # Eq. (32): the weakest region has no implicit flaws below its threshold
    @test all(i -> round(Int, p[i]) != 1 || states[i].logA == -Inf, eachindex(states))
    # Eq. (33): at ε_max all N explicit flaws are removed
    k_N = dm.k * (1 - 10.0^(m_o - m))
    @test k_N * (10ε_min)^m * V ≈ dm.k * V * (10ε_min)^m - n_p rtol = 1e-9

    # no stretch (stretch = 1, or the natural spread N^(1/m) is already wider): m_o = m,
    # k_o = k, no implicit flaws at all below ε_max (BA94: "k_GK = 0 for N = N'")
    for dm1 in (GradyKipp94Damage{Float64}(E = 53.1e9, m = 8.5, k = 3.0e39, stretch = 1),
                GradyKipp94Damage{Float64}(E = 53.1e9, m = 8.5, k = 3.0e39, stretch = 1.5))
        dm1_b, st1s = S.init_states(dm1, Xoshiro(2), n_p, V)
        @test all(st -> st.logA == -Inf, st1s)
        @test dm1_b.ε_max ≈ ε_min * n_p^(1 / m) rtol = 1e-12
    end
    @test_throws ArgumentError GradyKipp94Damage{Float64}(E = 1.0, m = 9, k = 1.0, stretch = 0.5)

    # the model stays isbits (no flaw array on the device)
    @test isbits(dm_b) && isbits(states[1])

    # flawless state: never activated
    @test S.update_damage(dm, init_state(dm), zero(M3), 0.0, (p = -1e-2 * dm.E, kin = k(1.0), c = c, c0 = c)).D == 0

    # Growth law, Eq. (34), only the explicit flaw (ln A_i = -Inf): dD^⅓/dt = c_g / R_s
    st = S.GradyKipp94State(0.0, 1e-4, -Inf)
    upd(dm, st, p, dt) = S.update_damage(dm, st, zero(M3), 0.0, (p = p, kin = k(dt), c = c, c0 = c))
    R_s = dm.rs_factor * k(1.0).dx
    c_g = dm.cg_factor * c
    @test upd(dm, st, 1e9, 1e-7) == st                                  # compression
    @test upd(dm, st, -0.9e-4 * dm.E, 1e-7) == st                       # below the threshold
    @test cbrt(upd(dm, st, -2.5e-4 * dm.E, 1e-9).D) ≈ 1e-9 * c_g / R_s
    st_1 = upd(dm, st, -2.5e-4 * dm.E, 1.0)
    @test st_1.D == 1                                                   # one crack destroys (no n_act / n_f cap)
    @test upd(dm, st_1, -2.5e-4 * dm.E, 1.0).D == 1                     # D <= 1
    st_h = S.GradyKipp94State(0.5, 1e-4, -Inf)
    @test upd(dm, st_h, -0.5e-4 * dm.E, 1.0) == st_h                    # never heals

    # compressive suppression: p > 0 enters as p / (1 - D_act)
    s_comp = 1.5e-4 * dm.E * M3(1, 0, 0, 0, -0.5, 0, 0, 0, -0.5)
    p_comp = 0.4e-4 * dm.E
    @test S.update_damage(dm, st, s_comp, 0.0, (p = p_comp, kin = k(1e-7), c = c, c0 = c)).D > 0
    @test S.update_damage(dm, st_h, s_comp, 0.0, (p = p_comp, kin = k(1e-7), c = c, c0 = c)) == st_h
    st_full = S.GradyKipp94State(0.5, 1.0, 1e-4, -Inf)
    st_full_upd = S.update_damage(dm, st_full, s_comp, 0.0, (p = p_comp, kin = k(1e-7), c = c, c0 = c))
    @test isfinite(st_full_upd.D) && st_full_upd.D == 0.5

    # explicit + implicit flaws against Eq. (34) written out with α_i of Eq. (20)
    k_loc = 1e36
    st_i  = S.GradyKipp94State(0.0, 1e-4, log(C_A * k_loc))
    ε_t   = 1e-3
    α     = 8π * c_g^3 * k_loc / ((m + 1) * (m + 2) * (m + 3))
    rate  = cbrt((c_g / R_s)^3 + ((m + 3) / 3 * cbrt(α) * ε_t^(m / 3))^3)
    @test (m + 3) / 3 * cbrt(α) * ε_t^(m / 3) > 0.5c_g / R_s              # both terms matter here
    @test cbrt(upd(dm, st_i, -ε_t * dm.E, 1e-9).D) ≈ 1e-9 * rate rtol = 1e-10    # dm: ε_max = Inf

    # beyond ε_max the original k is used (no explicit flaws left to subtract)
    dm_e  = GradyKipp94Damage{Float64}(E = 53.1e9, m = 8.5, k = 3.0e39, ε_max = 5e-4)
    st_e  = S.GradyKipp94State(0.0, 1e-4, -Inf)
    α_k   = 8π * c_g^3 * dm.k / ((m + 1) * (m + 2) * (m + 3))
    rate_k = cbrt((c_g / R_s)^3 + ((m + 3) / 3 * cbrt(α_k) * ε_t^(m / 3))^3)
    @test cbrt(upd(dm_e, st_e, -ε_t * dm.E, 1e-12).D) ≈ 1e-12 * rate_k rtol = 1e-10
    @test cbrt(upd(dm_e, st_e, -4e-4 * dm.E, 1e-9).D) ≈ 1e-9 * c_g / R_s   # below ε_max: k_i (= 0)

    # Float32 (GPU): k = 3e39 > floatmax(Float32), the log form keeps it finite
    dm32 = GradyKipp94Damage{Float32}(E = 53.1e9, m = 8.5, k = 3.0e39, ε_max = 5e-4)
    k32  = S.Kinematics(SMatrix{3,3,Float32,9}(I3), zero(SMatrix{3,3,Float32,9}), 1f-6, 1f-3, 1f-12, 1f-3)
    D32  = S.update_damage(dm32, S.GradyKipp94State(0f0, 1f-4, -Inf32), zero(SMatrix{3,3,Float32,9}), 0f0,
                           (p = Float32(-ε_t * dm.E), kin = k32, c = Float32(c), c0 = Float32(c))).D
    @test D32 isa Float32 && isfinite(D32)
    @test cbrt(D32) ≈ 1e-12 * rate_k rtol = 1e-4

    # stress degradation, Eq. (14), and fractured particles: same as the 1995 variant
    st_d = S.GradyKipp94State(0.25, 1e-4, -Inf)
    @test S.degradation(dm, st_d) == 0.75
    @test S.degrade_pressure(dm, st_d, -4.0) == -3.0 && S.degrade_pressure(dm, st_d, 4.0) == 4.0
    st_f = S.GradyKipp94State(0.995, 1e-4, -Inf)
    @test S.is_fractured(dm, st_f) && S.degrade_pressure(dm, st_f, -4.0) == 0
    st_lag = S.GradyKipp94State(0.9, 0.3, 1e-4, -Inf)
    @test S.damage_variable(st_lag) == 0.9 && S.strength_damage(st_lag) == 0.3

    # presets
    @test Basalt(Float32; damage = GradyKipp94Damage).damage isa GradyKipp94Damage{Float32}
    @test Basalt(Float64; damage = (GradyKipp94Damage, ShearDamage)).damage.tensile isa GradyKipp94Damage{Float64}
    @test Iron(Float64; damage = GradyKipp94Damage).damage isa GradyKipp94Damage{Float64}
    @test Aluminum(Float64; damage = GradyKipp94Damage).damage isa GradyKipp94Damage{Float64}
end

@testset "Delayed damage: same in all Grady-Kipp models" begin
    c, dx = 5000.0, 1e-3
    k(dt) = S.Kinematics(I3, zero(M3), 1e-6, 1e-3, dt, dx)
    # cracks fully grown (D = 1), stress not yet: only the delay acts
    models = ((GradyKipp94Damage, D_act -> S.GradyKipp94State(1.0, D_act, 1e-4, -Inf)),
              (GradyKipp95Damage, D_act -> S.GradyKipp95State(1.0, D_act, Int32(1), Int32(1))),
              (YanGradyKippDamage, D_act -> S.YanGradyKippState(1.0, D_act, 1e-4, 1.0, 10.0)))
    for (Model, state) in models
        flaws = Model === GradyKipp95Damage ? (flaws = Float32[1e-4],) : (;)
        make(; kw...) = Model{Float64}(; E = 53.1e9, m = 8.5, k = 3.0e39, flaws..., kw...)
        acting(dm, D_act, dt; c_loc = c) =
            S.update_damage(dm, state(D_act), zero(M3), 0.0, (p = 0.0, kin = k(dt), c = c_loc, c0 = c)).D_act

        tau = 1e-5                                                   # >> dx / c: lower bound inactive
        dm  = make(tau_c = tau)
        @test acting(make(), 0.2, 1e-9) == 1                         # default: immediate
        @test acting(dm, 0.2, 0.0) == 0.2                            # dt = 0 (stress export): unchanged
        @test (acting(dm, 0.2, 1e-6tau) - 0.2) / 1e-6tau ≈ (1 - exp(-10 * 0.8)) / tau rtol = 1e-4
        @test foldl((D_act, _) -> acting(dm, D_act, tau / 50), 1:50; init = 0.0) ≈ acting(dm, 0.0, tau)
        @test acting(dm, 0.0, 1.0) == 1                              # cracks always reach the stress

        # lower bound min_cells dx / c0, with the wave speed of the intact material
        @test dm.min_cells == 2.5 && make().min_cells == 0
        @test acting(make(tau_c = 1e-12), 0.0, 1e-7) == acting(make(tau_c = 2.5dx / c), 0.0, 1e-7)
        @test 0.2 < acting(make(min_cells = 2.5), 0.2, 1e-7) < 1
        @test acting(make(min_cells = 2.5), 0.2, 1e-7; c_loc = 0.6c) == acting(make(min_cells = 2.5), 0.2, 1e-7)

        # the sampling keeps the parameters of the delay
        dm_b, _ = S.init_states(make(tau_c = tau, a = 5.0, min_cells = 1.5),
                                Xoshiro(1), 100, 1e-4)
        @test (dm_b.tau_c, dm_b.a, dm_b.min_cells) == (tau, 5.0, 1.5)

        @test_throws ArgumentError make(tau_c = -1.0)
        @test_throws ArgumentError make(min_cells = -1.0)
        @test_throws ArgumentError make(a = 0.0)
    end

    # Float32 (GPU)
    dm32 = YanGradyKippDamage{Float32}(E = 53.1e9, m = 8.5, k = 3.0e39, tau_c = 1e-6)
    k32  = S.Kinematics(SMatrix{3,3,Float32,9}(I3), zero(SMatrix{3,3,Float32,9}), 1f-6, 1f-3, 1f-7, 1f-3)
    st32 = @inferred S.update_damage(dm32, S.YanGradyKippState(0.5f0, 0.1f0, 1f-4, 1f0, 10f0), zero(SMatrix{3,3,Float32,9}), 0f0,
                                     (p = -1f7, kin = k32, c = 5f3, c0 = 5f3))
    @test st32 isa S.YanGradyKippState{Float32} && 0.1f0 < st32.D_act < st32.D
end

@testset "Bulk viscosity" begin
    av = BulkViscosity(c_quad = 1.5, c_lin = 0.06)
    c, dx, ρ = 3000.0, 0.01, 1000.0
    @test S.viscous_pressure(av, kin(I3, 0.1 * I3; m = ρ, V0 = 1.0, dx = dx), c) == 0     # expansion: off
    divv = -10.0
    q = S.viscous_pressure(av, kin(I3, divv / 3 * I3; m = ρ, V0 = 1.0, dx = dx), c)
    @test q ≈ ρ * dx * (1.5 * dx * divv^2 - 0.06 * c * divv) && q > 0
end


@testset "Shear damage (Ivanov)" begin
    dm = ShearDamage()                       # ε_fb = 1e-4, B = 1e-11, p_c = 3e8
    st = init_state(dm)
    upd(Δεp, p) = S.update_damage(dm, st, zero(M3), Δεp, (p = p,))

    @test S.failure_strain(dm, 0.0) == 1e-4 && S.failure_strain(dm, 1.3e9) ≈ 1e-2   # brittle / ductile
    @test upd(0.0, 0.0) == st && upd(-1e-3, 0.0) == st        # no plastic flow: no damage
    @test upd(5e-5, 0.0).D ≈ 0.5
    @test upd(5e-5, 1.3e9).D ≈ 5e-3                           # confinement delays failure
    @test upd(1.0, 0.0).D == 1                                # capped
    @test S.degradation(dm, S.ShearDamageState(1.0)) == 1     # acts through the yield surface
    @test !S.is_fractured(dm, S.ShearDamageState(1.0))
    @test ShearDamage{Float32}() isa ShearDamage{Float32}
end

@testset "Combined damage" begin
    gk = GradyKipp95Damage{Float64}(E = 53.1e9, m = 8.5, k = 3.0e39)
    dm = CombinedDamage(gk, ShearDamage())

    # body initialization of the tensile part (flaws) works through the combination
    dm_b, states = S.init_states(dm, Xoshiro(1), 100, 1e-3)
    @test dm_b.tensile.flaws == S.init_states(gk, Xoshiro(1), 100, 1e-3)[1].flaws
    @test all(st -> st.tensile.n_flaws >= 1 && st.shear.D == 0, states)
    @test typeof(states[1]) === typeof(init_state(dm))

    gks(D) = S.GradyKipp95State(D, Int32(1), Int32(0))
    st = CombinedDamageState(gks(0.4), S.ShearDamageState(0.3))
    @test S.damage_variable(st) ≈ 0.7                                            # total damage
    @test S.damage_variable(CombinedDamageState(gks(0.8), S.ShearDamageState(0.5))) == 1
    @test S.degradation(dm, st) ≈ 0.6                                            # only GK scales s
    @test S.degrade_pressure(dm, st, -1.0) ≈ -0.6 && S.degrade_pressure(dm, st, 1.0) == 1.0
    @test S.is_fractured(dm, CombinedDamageState(gks(1.0), S.ShearDamageState(0.0))) && !S.is_fractured(dm, st)

    # strength damage: the acting (delayed) damage of the tensile part
    st_lag = CombinedDamageState(S.GradyKipp95State(0.8, 0.2, Int32(1), Int32(0)), S.ShearDamageState(0.3))
    @test S.damage_variable(st_lag) ≈ 1.0 && S.strength_damage(st_lag) ≈ 0.5

    # both parts are updated with the same arguments (flawless GK part: unchanged)
    st_new = S.update_damage(dm, st, zero(M3), 5e-5, S.ConstitutiveContext(kin(I3, zero(M3))))
    @test st_new.tensile == st.tensile && st_new.shear.D ≈ 0.8
end


# ---------------------------------------------------------------------------- #
#                           SolidMaterial pipeline                             #
# ---------------------------------------------------------------------------- #
"""
Drive one material point with a prescribed velocity gradient C(t), exactly like
the G2P2G kernel (trial F -> material model -> regularized F is stored).
Returns the final state, F, the external work Σ ½(τ_n + τ_{n+1}) : D dt V0 and
the last Cauchy stress.
"""
function drive(mat, st, Cfun, t_end, n; V0 = 1e-6, dx = 1e-3)
    dt, m, F = t_end / n, mat.ρ * V0, I3
    τ_old, work, σ = zero(M3), 0.0, zero(M3)
    for i in 1:n
        C  = Cfun((i - 0.5) * dt)
        Ft = (I3 + C * dt) * F
        σ, st_new = material_model(mat, st, Ft, C, V0, m, dt, dx)
        F  = S.regularize_deformation(mat, st, Ft)
        work += 0.5 * dt * dot(τ_old + det(F) * σ, (C + C') / 2) * V0
        τ_old, st = det(F) * σ, st_new
    end
    return st, F, work, σ
end

von_mises(σ) = sqrt(1.5) * norm(σ - tr(σ) / 3 * I3)

with_energy(st, e) = SolidMaterialState(c = st.c, e = e, eos_state = st.eos_state, elastic_state = st.elastic_state,
                                        plastic_state = st.plastic_state, damage_state = st.damage_state)
with_damage(st, D) = SolidMaterialState(c = st.c, e = st.e, eos_state = st.eos_state, elastic_state = st.elastic_state,
                                        plastic_state = st.plastic_state, damage_state = S.GradyKipp95State(D, Int32(1), Int32(0)))

@testset "SolidMaterial: reference state, stress assembly" begin
    V0, dx, dt = 1e-6, 1e-3, 1e-7

    # every configuration: the undeformed point at rest stays stress free and cold
    worst = 0.0
    for (_, mat) in material_zoo(Float64)
        mat isa SolidMaterial || continue
        st0 = initial_material_state(mat)
        σ, st1 = material_model(mat, st0, I3, zero(M3), V0, mat.ρ * V0, dt, dx)
        worst = max(worst, norm(σ) / 1e9, abs(st1.e), abs(st1.c - st0.c) / st0.c)
    end
    @test worst < 1e-12

    # hydrostatic compression (Murnaghan, no strength): σ = -p(ρ0 / J) I
    mat = SolidMaterial(eos = MurnaghanEOS{Float64}(2790.0, 26.7e9, 5.5, 0.9),
                        elasticity = HypoElasticity{Float64}(2.31e10), ρ = 2790.0)
    J   = 0.97
    σ, st = material_model(mat, initial_material_state(mat), cbrt(J) * I3, ((cbrt(J) - 1) / dt) * I3,
                           V0, mat.ρ * V0, dt, dx)
    p   = update_eos(mat.eos, init_state(mat.eos), mat.ρ / J, 0.0)[1].p
    @test σ ≈ -p * I3 && st.eos_state.p ≈ p
    @test st.e ≈ 0.5 * p * (1 - J) / mat.ρ rtol = 1e-10      # trapezoidal volume work ½(p_n + p) ΔV

    # σ = s - (p + q) I with deviator, EoS and viscosity
    mat = Basalt(Float64; eos = TillotsonEOS, elasticity = HypoElasticity, damage = NoDamage,
                 viscosity = BulkViscosity())
    st0 = initial_material_state(mat)
    C   = @SMatrix [-100.0 10.0 0.0; 10.0 -100.0 0.0; 0.0 0.0 -100.0]
    F   = I3 + C * dt
    σ, st1 = material_model(mat, st0, F, C, V0, mat.ρ * V0, dt, dx)
    q   = S.viscous_pressure(mat.viscosity, S.Kinematics(F, C, V0, mat.ρ * V0, dt, dx), st0.c)
    @test σ ≈ st1.elastic_state.s - (st1.eos_state.p + q) * I3
    @test q > 0 && st1.e > 0                                  # compression heats

    # dt = 0 (used by the export): the stored state is returned unchanged
    _, st2 = material_model(mat, st1, F, zero(M3), V0, mat.ρ * V0, 0.0, dx)
    @test st2.e == st1.e && st2.elastic_state == st1.elastic_state

    # material configurations: every option builds in both precisions, typos fail early
    configs = Iterators.product((Float32, Float64), (TillotsonEOS, MurnaghanEOS), (HypoElasticity, HyperElasticity))
    @test all(configs) do (T, eos, el)
        Iron(T; eos, elasticity = el, damage = GradyKipp95Damage) isa SolidMaterial{T} &&
            Basalt(T; eos, elasticity = el) isa SolidMaterial{T}
    end
    @test_throws ArgumentError Iron(Float64; eos = PolytropicEOS)          # no iron preset
    @test_throws ArgumentError Basalt(Float64; elasticity = NullPlasticity)  # not an elasticity
    # a ready-made instance is used as it is
    @test Basalt(Float64; eos = MurnaghanEOS{Float64}(2790.0, 1e10, 5.0, 0.9)).eos.K0 == 1e10
end

@testset "SolidMaterial: energy update" begin
    V0, dx = 1e-6, 1e-3
    murnaghan = MurnaghanEOS{Float64}(2790.0, 26.7e9, 5.5, 0.9)

    # Isentropic compression loop J: 1 -> 0.9 -> 1 (Tillotson, no strength): e returns
    # to 0, and the trapezoidal update in p is second order (explicit p_n: first)
    mat = SolidMaterial(eos = Basalt(Float64).eos, elasticity = HypoElasticity{Float64}(0.0), ρ = 2790.0)
    function cycle(n)
        dt, st, J, e_max = 1e-5 / n, initial_material_state(mat), 1.0, 0.0
        for i in 1:n
            J_new = 1 - 0.1 * sin(π * i / n)^2
            C = ((cbrt(J_new / J) - 1) / dt) * I3
            _, st = material_model(mat, st, cbrt(J_new) * I3, C, V0, mat.ρ * V0, dt, dx)
            J, e_max = J_new, max(e_max, st.e)
        end
        return abs(st.e), e_max
    end
    (e1, e_max), (e2, _) = cycle(100), cycle(200)
    @test e1 < 1e-4 * e_max
    @test e1 / e2 > 3

    # Elastic shear cycle: (almost) no heat, for both elasticity models
    γ̇ = 50.0
    Cs(t) = γ̇ * sin(2π * t / 1e-4) * @SMatrix [0.0 1.0 0.0; 0.0 0.0 0.0; 0.0 0.0 0.0]
    W_max = 2.31e10 * (γ̇ * 1e-4 / π)^2 / 4 / 2790.0          # rough peak elastic energy per mass
    @test maximum((HyperElasticity{Float64}(2.31e10), HypoElasticity{Float64}(2.31e10))) do el
        mat = SolidMaterial(eos = murnaghan, elasticity = el, ρ = 2790.0)
        abs(drive(mat, initial_material_state(mat), Cs, 1e-4, 400)[1].e)
    end < 1e-3 * W_max

    # Plastic shear: external work = heat + stored elastic energy, heat > 0, and the
    # von Mises stress sits on the hardened yield surface
    σ_y, H = 1e8, 1e9
    mat = SolidMaterial(eos = murnaghan, elasticity = HyperElasticity{Float64}(2.31e10),
                        plasticity = J2Plasticity{Float64}(σ_y0 = σ_y, H = H), ρ = 2790.0)
    st, F, work = drive(mat, initial_material_state(mat), t -> 2e3 * @SMatrix([0.0 1.0 0.0; 0.0 0.0 0.0; 0.0 0.0 0.0]), 1e-4, 1000)
    W_el = S.elastic_energy(mat.elasticity, st.elastic_state, det(F)) * V0
    @test st.e > 0
    @test work ≈ mat.ρ * V0 * st.e + W_el rtol = 1e-3
    τ = mat.elasticity.μ * (st.elastic_state.bbar_e - tr(st.elastic_state.bbar_e) / 3 * I3)
    @test sqrt(1.5) * norm(τ / det(F)) ≈ σ_y + H * st.plastic_state.eps_p rtol = 1e-6

    # No jump of the update at e = 0 (Tillotson clips e < 0): otherwise rounding noise
    # of the atomics is amplified and multithreaded runs diverge
    al  = Aluminum(Float64)
    st0 = initial_material_state(al)
    C   = -1e6 * I3
    stp(e) = material_model(al, with_energy(st0, e), I3 + 1e-8 * C, C, 1e-12, 2.7e-9, 1e-8, 2.5e-4)
    (σp, sp), (σm, sm) = stp(1e-20), stp(-1e-20)
    @test sp.eos_state.p > 1e9
    @test abs(sp.eos_state.p - sm.eos_state.p) < 1e-12 * sp.eos_state.p && abs(sp.e - sm.e) < 1e-9
end

@testset "SolidMaterial: damage and plasticity inside material_model" begin
    # Grady-Kipp (basalt, flaws of a body of n_p points): tension breaks the point and removes
    # the tensile stress, compression leaves it intact and identical to the undamaged material.
    # The point with the most flaws is driven (fastest growth, D = 1 well within 1 µs).
    n_p, V0 = 1000, 1e-6
    intact = Basalt(Float64; damage = NoDamage)
    gk, states_gk = initial_material_states(Basalt(Float64), Xoshiro(3), n_p, n_p * V0)
    st_gk = argmax(st -> st.damage_state.n_flaws, states_gk)
    for (C, broken) in ((1e4 * I3, true), (-1e4 * I3, false))
        st, _, _, σ  = drive(gk, st_gk, t -> C, 1e-6, 50; V0)
        _, _, _, σ_i = drive(intact, initial_material_state(intact), t -> C, 1e-6, 50; V0)
        if broken
            @test st.damage_state.D == 1                        # all flaws active: n_act / n_f = 1
            @test norm(σ) < 1e-6 * norm(σ_i) && tr(σ_i) > 0     # no tension in fragments
        else
            @test st.damage_state.D == 0
            @test σ == σ_i
        end
    end

    # J2 with hypoelasticity (iron, perfect plasticity): pure shear far beyond yield,
    # the stress stays on the yield surface and the plastic work becomes heat
    σ_Y   = 2.5e8
    plast = Iron(Float64; eos = TillotsonEOS, elasticity = HypoElasticity, plasticity = J2Plasticity(σ_y0 = σ_Y))
    elast = Iron(Float64; eos = TillotsonEOS, elasticity = HypoElasticity)
    shear(t) = 1e3 * @SMatrix [0.0 1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 0.0]
    st_p, _, _, σ_p = drive(plast, initial_material_state(plast), shear, 1e-5, 100)
    st_e, _, _, σ_e = drive(elast, initial_material_state(elast), shear, 1e-5, 100)
    @test von_mises(σ_e) > 10σ_Y                                # loaded far beyond yield ...
    @test von_mises(σ_p) ≈ σ_Y rtol = 1e-10                     # ... but plastic stays on it
    @test st_p.plastic_state.eps_p > 0
    @test st_p.e > 1e5 * abs(st_e.e)                            # dissipation only with plasticity
end

@testset "SolidMaterial: pressure dependent strength inside material_model" begin
    V0, n_p = 1e-6, 1000

    # Modified Lundborg (basalt, Table 6) under compression + shear far beyond yield:
    #   - the stress sits on the surface at the pressure of the EoS (elastic density ρ J_p)
    #   - dilatancy raises the pressure compared to qψ = 0, ε_v^p > 0
    #   - external work = internal energy + stored elastic energy (energy update unchanged)
    lund  = Basalt(Float64; damage = NoDamage, plasticity = LundborgPlasticity)
    lund0 = Basalt(Float64; damage = NoDamage,
                   plasticity = LundborgPlasticity(; Y0 = 90e6, Ym = 1.5e9, μi = 1.5, μd = 0.8, qψ = 0.0))
    cshear(t) = 1e4 * @SMatrix([0.0 1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 0.0]) - 200.0 * I3
    st_l, F_l, work_l, σ_l = drive(lund, initial_material_state(lund), cshear, 1e-5, 400; V0)
    st_0, _, _, σ_0        = drive(lund0, initial_material_state(lund0), cshear, 1e-5, 400; V0)
    p_l = -tr(σ_l) / 3
    @test st_l.plastic_state.eps_v > 0.01 && iszero(st_0.plastic_state.eps_v)
    @test p_l > -tr(σ_0) / 3 + 1e8
    @test von_mises(σ_l) / sqrt(3) ≈ S.yield_strength(lund.plasticity.strength, p_l, 0.0, 0.0, 1.0)[1] rtol = 1e-3
    # the stored EoS state is the pure EoS pressure at ρ_e = J_p ρ
    J_l = det(F_l)
    @test st_l.eos_state.p ≈ update_eos(lund.eos, init_state(lund.eos), exp(st_l.plastic_state.eps_v) * lund.ρ / J_l, st_l.e)[1].p rtol = 1e-6
    W_el = S.elastic_energy(lund.elasticity, st_l.elastic_state, J_l) * V0
    @test st_l.e > 0
    @test work_l ≈ lund.ρ * V0 * st_l.e + W_el rtol = 1e-3

    # Coupling damage <-> deviator (damage_degrades_deviator), fully damaged point (D = 1)
    # under compression + shear:
    #   NullPlasticity, Lundborg-Yan(degrade_deviator = true): the damage model removes the shear
    #   Collins, Lundborg-Yan (default): the rubble keeps its frictional strength Y_d(p)
    dm   = GradyKipp95Damage{Float64}(E = 53.1e9, m = 8.5, k = 3.0e39)
    coll = CollinsPlasticity(; Y0 = 1e5, Ym = 1.5e9, μi = 1.5, μd = 0.8)
    rubble(pl) = Basalt(Float64; damage = dm, plasticity = pl)
    run_D1(mat) = drive(mat, with_damage(initial_material_state(mat), 1.0), cshear, 1e-5, 400; V0)
    τ_dev(σ) = von_mises(σ) / sqrt(3)
    for (pl, keeps_shear) in ((NullPlasticity, false), (coll, true), (LundborgPlasticity, true),
                              (LundborgPlasticity(; Y0 = 90e6, Ym = 1.5e9, μi = 1.5, μd = 0.8, qψ = 0.256,
                                                  degrade_deviator = true), false))
        mat = rubble(pl)
        st, F, work, σ = run_D1(mat)
        p = -tr(σ) / 3
        @test p > 1e8                                               # compressed, pressure not degraded
        if keeps_shear
            @test τ_dev(σ) ≈ S.yield_strength(mat.plasticity.strength, p, 0.0, 1.0, 1.0)[1] rtol = 1e-3
            @test τ_dev(σ) > 0.1 * p                                # frictional rubble keeps shear
            # energy closes with the UNdegraded stored energy (g = 1)
            @test work ≈ mat.ρ * V0 * st.e + S.strain_energy(mat, st, F) * V0 rtol = 1e-3
        else
            @test τ_dev(σ) < 1e-10 * p
        end
    end

    # Delay: a yield surface that contains D uses the ACTING damage D_act. A point whose cracks
    # have grown (D = 1) but whose stress has not yet responded (D_act = 0) still has the
    # intact strength; with D_act = 1 it is rubble. (Flawless state: the damage does not
    # evolve, so only the t_n value matters.)
    lag_mat = Basalt(Float64; plasticity = LundborgPlasticity,
                     damage = GradyKipp95Damage{Float64}(E = 53.1e9, m = 8.5, k = 3.0e39, tau_c = 1e-6))
    with_gk(st, D, D_act) = remake_state(st; damage_state = S.GradyKipp95State(D, D_act, Int32(1), Int32(0)))
    st_i = initial_material_state(lag_mat)
    Cc = 1e6 * @SMatrix([0.0 1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 0.0])          # shear far beyond Y_d
    Fc = cbrt(0.98) * (I3 + 1e-7 * Cc)                                       # compressed, p ≈ 0.5 GPa
    one_step(st) = first(material_model(lag_mat, st, Fc, Cc, V0, lag_mat.ρ * V0, 1e-7, 1e-3))
    @test one_step(with_gk(st_i, 1.0, 0.0)) == one_step(with_gk(st_i, 0.0, 0.0))
    @test τ_dev(one_step(with_gk(st_i, 1.0, 1.0))) < τ_dev(one_step(with_gk(st_i, 1.0, 0.0)))

    # Collins + Grady-Kipp in tension: the acting (undegraded) deviator drives the damage,
    # the fully damaged point carries neither tension nor shear
    gk_c, states_c = initial_material_states(rubble(coll), Xoshiro(3), n_p, n_p * V0)
    st_c = argmax(st -> st.damage_state.n_flaws, states_c)
    st, _, _, σ = drive(gk_c, st_c, t -> 1e4 * I3 + 1e3 * @SMatrix([0.0 1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 0.0]), 1e-6, 50; V0)
    @test st.damage_state.D == 1
    @test norm(σ) < 1e-6 * 1e9
end

# ---------------------------------------------------------------------------- #
#                   Coupling interfaces of the SolidMaterial pipeline          #
# ---------------------------------------------------------------------------- #
# Test component: no plastic flow, but a constant volumetric coupling (f_ρ, f_p, Δp); its
# state records what it saw of the ConstitutiveContext (ctx must be the real type).
struct ProbePlasticity{T} <: S.AbstractPlasticity
    f_ρ::T
    f_p::T
    Δp::T
end
struct ProbeState{T}
    p::T
    ρ::T
    ρ_e::T
    K::T
    e::T
end
S.init_state(::ProbePlasticity{T}) where {T} = ProbeState(zero(T), zero(T), zero(T), zero(T), zero(T))
S.volumetric_coupling(pl::ProbePlasticity, ::ProbeState) = (pl.f_ρ, pl.f_p, pl.Δp)
S.equivalent_plastic_strain(::ProbeState) = false          # no catch-all: every state names its accessors
S.return_map(::ProbePlasticity, st::ProbeState, s_tr, G, ctx::S.ConstitutiveContext) =
    (s_tr, typeof(st)(ctx.p, ctx.ρ, ctx.ρ_e, ctx.K, ctx.e))

@testset "SolidMaterial: coupling interfaces (ConstitutiveContext, volumetric_coupling)" begin
    V0, dx, dt = 1e-6, 1e-3, 1e-7
    eos = Basalt(Float64).eos
    mk(f_ρ, f_p, Δp) = SolidMaterial(eos = eos, elasticity = HypoElasticity{Float64}(2.31e10),
                                     plasticity = ProbePlasticity(f_ρ, f_p, Δp), ρ = 2790.0)
    p_eos(ρ, e) = update_eos(eos, init_state(eos), ρ, e)[1].p
    J  = 0.98
    F  = cbrt(J) * I3
    C  = ((cbrt(J) - 1) / dt) * I3

    # neutral coupling: identical to the material without the component
    ref  = SolidMaterial(eos = eos, elasticity = HypoElasticity{Float64}(2.31e10), ρ = 2790.0)
    σ_r, st_r = material_model(ref, initial_material_state(ref), F, C, V0, 2790.0 * V0, dt, dx)
    m1 = mk(1.0, 1.0, 0.0)
    σ_1, st_1 = material_model(m1, initial_material_state(m1), F, C, V0, 2790.0 * V0, dt, dx)
    @test σ_1 == σ_r && st_1.e == st_r.e

    # density and pressure factors: the EoS sees ρ_e = f_ρ ρ, p = p_EoS / f_p
    mat = mk(1.01, 1.2, 0.0)
    σ, st = material_model(mat, initial_material_state(mat), F, C, V0, mat.ρ * V0, dt, dx)
    ρ = mat.ρ / J
    @test st.plastic_state.ρ ≈ ρ && st.plastic_state.ρ_e ≈ 1.01ρ
    @test st.plastic_state.p ≈ p_eos(1.01ρ, 0.0) / 1.2                  # trial pressure p(ρ_e, e_n)
    @test st.plastic_state.K > 0 && st.plastic_state.e == 0
    @test -tr(σ) / 3 ≈ st.eos_state.p / 1.2                              # stored: pure EoS pressure

    # pressure contribution: added to the stress and the trial pressure, NOT stored in the
    # EoS state (otherwise it would count twice in the next step); a point at rest stays cold
    mat = mk(1.0, 1.0, 5e7)
    st0 = initial_material_state(mat)
    σ, st = material_model(mat, st0, I3, zero(M3), V0, mat.ρ * V0, dt, dx)
    @test σ ≈ -5e7 * I3 && st.eos_state.p == 0 && st.plastic_state.p == 5e7 && st.e == 0
    σ2, st2 = material_model(mat, st, I3, zero(M3), V0, mat.ρ * V0, dt, dx)
    @test σ2 ≈ -5e7 * I3 && st2.e == 0                                 # no accumulation

    # the pipeline is type stable with the context (also Float32) and allocation free
    m32 = SolidMaterial(eos = Basalt(Float32).eos, elasticity = HypoElasticity{Float32}(2.31f10),
                        plasticity = ProbePlasticity(1.01f0, 1.1f0, 1f6), ρ = 2790f0)
    args = (m32, initial_material_state(m32), SMatrix{3,3,Float32,9}(F), SMatrix{3,3,Float32,9}(C),
            1f-6, 2790f0 * 1f-6, 1f-7, 1f-3)
    σ32, st32 = @inferred material_model(args...)
    @test eltype(σ32) === Float32 && st32.plastic_state isa ProbeState{Float32}
    @test allocs(material_model, args...) == 0
end


@testset "SolidMaterial: fractured particles" begin
    V0, dx, dt = 1e-6, 1e-3, 1e-8
    dm  = GradyKipp95Damage{Float64}(E = 53.1e9, m = 8.5, k = 3.0e39)
    mat = Basalt(Float64; damage = dm, viscosity = BulkViscosity())
    nov = Basalt(Float64; damage = dm)
    m   = mat.ρ * V0
    st0 = initial_material_state(mat)
    stf = with_damage(st0, 1.0)
    C   = -1e4 * I3                                           # recompaction

    # F of a fractured particle carries no shear information: F -> J^⅓ I, J ≤ J_max
    Fa = @SMatrix [3.0 0.5 0.0; 0.0 0.5 0.0; 0.1 0.0 1.2]
    @test S.regularize_deformation(mat, stf, Fa) ≈ cbrt(det(Fa)) * I3
    @test S.regularize_deformation(mat, st0, Fa) == Fa        # intact: unchanged
    @test det(S.regularize_deformation(mat, stf, 50.0 * I3)) ≈ dm.J_max

    # artificial viscosity is off in expanded fragments (J > 1), on in compression
    σ(mt, F) = first(material_model(mt, stf, (I3 + C * dt) * F, C, V0, m, dt, dx))
    @test σ(mat, cbrt(2.0) * I3) ≈ σ(nov, cbrt(2.0) * I3)
    @test tr(σ(mat, 0.9 * I3)) < tr(σ(nov, 0.9 * I3))

    # At the clamp J = J_max the volume work uses det F of the velocity field, not the
    # clamped J: a hot expanded fragment (p > 0) that keeps expanding cools down
    # (Δv = 0 at the clamp created energy out of nothing).
    _, st1 = material_model(mat, with_energy(stf, 5e7), (I3 + 1e4dt * I3) * cbrt(dm.J_max) * I3, 1e4 * I3, V0, m, dt, dx)
    @test S.bulk_pressure(mat, st1) > 0 && st1.e < 5e7

    # Cold elastic expansion: c_0 is the lower bound of c_b (cold Tillotson c_b < c_0)
    _, st2 = material_model(mat, st0, 1.3 * I3, zero(M3), V0, m, 0.0, dx)
    @test st2.c ≈ sqrt(S.reference_soundspeed(mat.eos)^2 + 4 * 2.31e10 / (3 * mat.ρ / 1.3^3))

    # Hot expanded gas keeps its own c_b if it exceeds c_0 (J > 1 no longer forces c_0)
    nod = Basalt(Float64; damage = NoDamage)
    sth = with_energy(initial_material_state(nod), 2e8)
    _, st_h = material_model(nod, sth, cbrt(1.5) * I3, zero(M3), V0, m, 0.0, dx)
    c_hot = S.update_eos(nod.eos, sth.eos_state, nod.ρ / 1.5, st_h.e)[2]
    @test c_hot > 2 * S.reference_soundspeed(nod.eos)
    @test st_h.c ≈ sqrt(max(c_hot, S.reference_soundspeed(nod.eos))^2 + 4 * 2.31e10 / (3 * nod.ρ / 1.5))


    # extreme compression in one step stays finite
    Cx = -2e6 * I3
    _, st3 = material_model(mat, st0, I3 + Cx * 1e-7, Cx, V0, m, 1e-7, dx)
    @test isfinite(st3.e) && st3.e > 0

    # ... and its sound speed sees the NEW energy: c_b(ρ, e_{n+1}) > c_b(ρ, e_n) after the
    # shock heating, the CFL step must follow the larger value
    ρ3   = mat.ρ / det(I3 + Cx * 1e-7)
    c_e0 = S.update_eos(mat.eos, st0.eos_state, ρ3, 0.0)[2]
    c_e1 = S.update_eos(mat.eos, st0.eos_state, ρ3, st3.e)[2]
    @test c_e1 > c_e0 && st3.c >= c_e1

    # Fractured particles carry no shear: the elastic state is reset, the stored (degraded)
    # energy g_n W_n goes into heat, G (and c) stays bounded
    D_f = 0.995                                               # ≥ D_frac, g_n = 0.005
    s_n = @SMatrix [0.0 2e8 0.0; 2e8 0.0 0.0; 0.0 0.0 0.0]
    for (el, el_n) in ((HypoElasticity, S.HypoElasticState(s_n)),
                       (HyperElasticity, S.HyperElasticState(SMatrix{3, 3}(Diagonal([1.5, 1 / 1.5, 1.0])))))
        mf  = Basalt(Float64; elasticity = el, damage = dm)
        st_n = S.remake_state(with_damage(initial_material_state(mf), D_f); elastic_state = el_n)
        W_n = (1 - D_f) * S.elastic_energy(mf.elasticity, el_n, 1.0)
        σ5, st5 = material_model(mf, st_n, I3, zero(M3), V0, m, 0.0, dx)
        @test st5.elastic_state == init_state(mf.elasticity)
        @test norm(σ5 - tr(σ5) / 3 * I3) < 1e-6 * norm(σ5) + 1e-6
        @test W_n > 0
        @test st5.e ≈ W_n / mf.ρ rtol = 1e-10
        @test st5.c <= sqrt(S.reference_soundspeed(mf.eos)^2 + 4 * 2.31e10 / (3 * mf.ρ)) * (1 + 1e-12)
    end
end


@testset "Yield surface sees the acting (degraded) tension" begin
    # Lundborg (damage in the yield surface) + Grady-Kipp, D_act = 0.5, under tension:
    # raw Tillotson p ≈ -100 MPa lies below the tensile apex p_t ≈ -56 MPa (Y_i = 0), the
    # acting (1 - D) p ≈ -50 MPa above it (Y > 0). The small elastic shear must survive.
    V0, dx, dt = 1e-6, 1e-3, 1e-7
    mat = Basalt(Float64; plasticity = LundborgPlasticity)
    st  = with_damage(initial_material_state(mat), 0.5)
    J   = 1 / (1 - 100e6 / mat.eos.A)
    C   = M3(0, 0, 0, 1e3, 0, 0, 0, 0, 0)                    # ∂v_x/∂y = 1e3 /s
    F   = (I3 + dt * C) * cbrt(J) * I3
    σ, st1 = material_model(mat, st, F, C, V0, mat.ρ * V0, dt, dx)
    @test S.pressure(st1.eos_state) < -90e6                   # raw tension of the EoS
    @test σ[1, 2] ≈ S.shear_modulus(mat.elasticity) * 1e3 * dt rtol = 0.05   # elastic, not cut to 0
end

@testset "Collins: negative-pressure cap inside material_model (miluphcuda)" begin
    # Fully damaged basalt (Grady-Kipp, D = 1) stretched far into tension. With the cap of
    # miluphcuda the rubble holds the residual isotropic tension p_t = max(Y0d,
    # tensile_pressure_limit) and no shear (Y_d = 0 at p ≤ -Y0d); with p_t = 0 nothing is
    # left (identical to the Grady-Kipp degradation).
    V0  = 1e-6
    dm  = GradyKipp95Damage{Float64}(E = 53.1e9, m = 8.5, k = 3.0e39)
    Cst(t) = 1e4 * I3 + 1e3 * @SMatrix([0.0 1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 0.0])
    for (Y0d, p_lim) in ((0.0, 0.0), (2e6, 0.0), (1e5, 5e6))
        pl  = CollinsPlasticity(; Y0 = 1e5, Ym = 1.5e9, μi = 1.5, μd = 0.8, Y0d, tensile_pressure_limit = p_lim)
        mat = Basalt(Float64; damage = dm, plasticity = pl)
        st, F, work, σ = drive(mat, with_damage(initial_material_state(mat), 1.0), Cst, 1e-6, 50; V0)
        p_t = max(Y0d, p_lim)
        @test -tr(σ) / 3 ≈ -p_t atol = 1e-6 * 1e9                      # residual tension, not more
        @test von_mises(σ) < 1e-6 * 1e9                                 # no shear in rubble under tension
        @test S.pressure(st.eos_state) < -10p_t - 1e7                   # the raw EoS tension is much larger
        @test S.bulk_pressure(mat, st) ≈ -p_t atol = 1e-6               # stored state = acting pressure
        @test isfinite(st.e)
    end

    # partially damaged (D = 0.5, not fractured): tension released by (1 - D), floor -p_t
    pl  = CollinsPlasticity(; Y0 = 1e5, Ym = 1.5e9, μi = 1.5, μd = 0.8, tensile_pressure_limit = 5e6)
    mat = Basalt(Float64; damage = dm, plasticity = pl)
    st0 = with_damage(initial_material_state(mat), 0.5)
    p_acts = map((1.0001, 1.0003, 1.002, 1.02)) do J                    # p_raw ≈ -2.7, -8, -53, -500 MPa
        σ, st1 = material_model(mat, st0, cbrt(J) * I3, zero(M3), V0, mat.ρ * V0, 0.0, 1e-3)
        p_raw  = S.pressure(st1.eos_state)
        p_exp  = p_raw >= -5e6 ? p_raw : min(0.5 * p_raw, -5e6)
        @test -tr(σ) / 3 ≈ p_exp rtol = 1e-12
        p_raw >= -5e6 ? :held : (0.5 * p_raw > -5e6 ? :floor : :released)
    end
    @test p_acts == (:held, :floor, :released, :released)               # all branches of the cap
end