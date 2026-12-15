# ---------------------------------------------------------------------------- #
#                  Grady-Kipp damage, flaw statistics after Yan et al.          #
# ---------------------------------------------------------------------------- #
# Yan et al., Icarus 455 (2026) 117080, Sec. 3.3, Eqs. (15)-(19).
#
# Instead of explicit flaws (Benz & Asphaug 1995, N_flaw = n_p ln n_p) every
# particle only stores three numbers of its flaw population:
#   ε_min,p   activation strain of its weakest flaw:   index j uniform in [1, 10^m]
#             -> ε_min,p ∈ [ε_min,V, 10 ε_min,V],  ε_min,V = (kV)^(-1/m)
#   n_f,p     number of flaws, normal approximation of Binomial(n_tot, 1/n_p)
#   ε_max,p   activation strain of its strongest flaw, N_max ≈ n_tot
# with n_tot fixed by the material (not by the resolution), n_tot > 100 n_p.
#
# Evolution (per particle), Eq. (17)-(19):
#   ε      = σ_max / ((1 - D) E)
#   n_act  = min((ε / ε_min,p)^m_p, n_f,p),  m_p = ln n_f,p / ln(ε_max,p / ε_min,p)
#   dD^⅓/dt = n_act c_g / R_s,   D <= n_act / n_f   (cap as in Benz & Asphaug)
#
# lag > 0: the stress is degraded with an acting damage D_act that relaxes towards D
# with τ = lag dx / c (same as GradyKipp95Damage, see there). Yan et al. degrade the
# stress one step late (Sec. 4.1.5); lag ≈ 0.5 corresponds to that at CFL ≈ 0.4.
struct YanGradyKippDamage{T} <: AbstractDamage
    E::T
    m::Float64
    k::Float64
    n_tot::Float64
    cg_factor::T
    rs_factor::T
    D_frac::T
    J_max::T
    lag::T
end

function YanGradyKippDamage{T}(; E, m, k, n_tot = 1e9, cg_factor = 0.4, rs_factor = 0.31,
                               D_frac = 0.99, J_max = 10.0, lag = 0.0) where {T}
    return YanGradyKippDamage{T}(T(E), Float64(m), Float64(k), Float64(n_tot), T(cg_factor),
                                 T(rs_factor), T(D_frac), T(J_max), T(lag))
end

struct YanGradyKippState{T}
    D::T          # damage
    D_act::T      # damage that degrades the stress (= D for lag = 0)
    ε_min::T      # weakest flaw of the particle
    m_p::T        # local Weibull exponent
    n_f::T        # number of flaws (0: flawless)
end

init_state(::YanGradyKippDamage{T}) where {T} = YanGradyKippState(zero(T), zero(T), T(Inf), one(T), zero(T))

function init_states(dm::YanGradyKippDamage{T}, rng, n_p::Integer, V::Real) where {T}
    kV  = dm.k * Float64(V)
    m   = dm.m
    nt  = dm.n_tot
    nt > 10.0^m || @warn "YanGradyKippDamage: n_tot = $nt should exceed 10^m = $(10.0^m)"
    Ps  = 1 / n_p
    μn  = Ps * nt
    σn  = sqrt(Ps * nt * (1 - Ps))
    states = Vector{YanGradyKippState{T}}(undef, n_p)
    for i in 1:n_p
        j_min = 1 + rand(rng) * (10.0^m - 1)                 # index of the weakest flaw
        ε_min = (j_min / kV)^(1 / m)
        n_f   = max(μn + σn * randn(rng), 2.0)
        N_max = max(nt + log(rand(rng)) * n_p, j_min * 1.0001)   # exponential, N_max <= n_tot
        ε_max = (N_max / kV)^(1 / m)
        m_p   = log(n_f) / log(ε_max / ε_min)
        states[i] = YanGradyKippState(zero(T), zero(T), T(ε_min), T(m_p), T(n_f))
    end
    return dm, states
end

damage_variable(st::YanGradyKippState) = st.D
@inline strength_damage(st::YanGradyKippState) = st.D_act  # the strength follows the delayed response

@inline degradation(::YanGradyKippDamage, st::YanGradyKippState) = one(st.D_act) - st.D_act
@inline is_fractured(dm::YanGradyKippDamage, st::YanGradyKippState) = st.D_act >= dm.D_frac

# Tension degraded with (1 - D_act), none at all in fractured particles (see GradyKipp95Damage)
@inline function degrade_pressure(dm::YanGradyKippDamage, st::YanGradyKippState, p)
    p < zero(p) || return p
    return is_fractured(dm, st) ? zero(p) : (one(st.D_act) - st.D_act) * p
end
@inline fractured_max_J(dm::YanGradyKippDamage) = dm.J_max

# s is the UNDEGRADED deviator of t_{n+1} (after the return map), see GradyKipp95Damage.
@inline function update_damage(dm::YanGradyKippDamage, st::YanGradyKippState{T}, s, Δεp, ctx) where {T}
    st.n_f > zero(T) || return st
    kin, c = ctx.kin, ctx.c

    # local tensile strain from the UNDAMAGED stress (s undegraded, ctx.p undegraded):
    # ε = σ_max / E. Benz & Asphaug write σ_damaged / ((1 - D) E), which is the same only
    # if the whole tensor is scaled with (1 - D); with a yield surface that contains D
    # (Lundborg, Collins: deviator not degraded) that form overestimated ε by 1/(1 - D)
    # and accelerated the damage itself.
    σ     = s - T(ctx.p) * I
    ε_eff = max_principal_stress(σ) / dm.E

    D = st.D
    if ε_eff > st.ε_min
        n_act = min((ε_eff / st.ε_min)^st.m_p, st.n_f)
        R_s   = dm.rs_factor * kin.dx
        ΔD13  = kin.dt * n_act * dm.cg_factor * c / R_s
        D13   = cbrt(D)
        D13   = max(D13, min(D13 + ΔD13, cbrt(n_act / st.n_f)))
        D     = D13^3
    end
    # acting damage: relaxes towards D with τ = lag dx / c
    D_act = if iszero(dm.lag) || st.D_act >= D
        D
    else
        τ = dm.lag * kin.dx / max(T(c), eps(T))
        st.D_act + (D - st.D_act) * (one(T) - exp(-kin.dt / τ))
    end
    return YanGradyKippState(D, D_act, st.ε_min, st.m_p, st.n_f)
end