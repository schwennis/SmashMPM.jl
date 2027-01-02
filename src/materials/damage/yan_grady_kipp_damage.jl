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
#   ε      = effective_tensile_strain(s, p, D_act, E), undegraded s and p:
#            (σ_max(s) - p) / E                 p ≤ 0 (tension)
#            (σ_max(s) - p / (1 - D_act)) / E   p > 0 (compression)
#            Equals σ_max / ((1 - D_act) E) of the degraded stress if the damage model scales
#            the deviator (e.g. J2Plasticity). If the yield surface contains D (Lundborg,
#            Collins), s is not scaled and that form would overestimate ε.
#   n_act  = min((ε / ε_min,p)^m_p, n_f,p),  m_p = ln n_f,p / ln(ε_max,p / ε_min,p)
#   dD^⅓/dt = n_act c_g / R_s,   D <= n_act / n_f   (cap as in Benz & Asphaug)
#
# Optional delayed damage (not part of Yan et al.): the stress is degraded with an acting
# damage D_act that follows D with a bounded rate, same as in GradyKipp95Damage
# (`delayed_damage` in tensile_damage_helpers.jl). Yan et al. only degrade the stress one
# step late (Sec. 4.1.5), i.e. by ≈ CFL dx / c.
struct YanGradyKippDamage{T} <: AbstractDamage
    E::T
    m::Float64
    k::Float64
    n_tot::Float64
    cg_factor::T
    rs_factor::T
    D_frac::T
    J_max::T
    tau_c::T                # delayed damage: 1 / (maximum rate of D_act) in s
    a::T                    # delayed damage: sharpness of the rate limit
    min_cells::T            # lower bound of the delay, τ >= min_cells * dx / c0
end

"""
    YanGradyKippDamage{T}(; E, m, k, n_tot = 1e9, cg_factor = 0.4, rs_factor = 0.31,
                          D_frac = 0.99, J_max = 10, tau_c = 0, a = 10,
                          min_cells = tau_c > 0 ? 1 / cg_factor : 0)

Grady-Kipp damage with the flaw statistics of Yan et al. (2026): every particle only stores
its weakest flaw, a local Weibull exponent and its number of flaws. `n_tot` is the number of
flaws of the body, it should exceed 10^m and 100 times the number of particles.

`D_frac`, `J_max` and the delayed damage (`tau_c`, `a`, `min_cells`) have the same meaning
as in [`GradyKipp95Damage`](@ref).
"""
function YanGradyKippDamage{T}(; E, m, k, n_tot = 1e9, cg_factor = 0.4, rs_factor = 0.31,
                               D_frac = 0.99, J_max = 10.0, tau_c = 0.0, a = 10.0,
                               min_cells = tau_c > 0 ? 1 / cg_factor : 0.0) where {T}
    check_delay("YanGradyKippDamage", tau_c, a, min_cells)
    return YanGradyKippDamage{T}(T(E), Float64(m), Float64(k), Float64(n_tot), T(cg_factor),
                                 T(rs_factor), T(D_frac), T(J_max), T(tau_c), T(a), T(min_cells))
end

struct YanGradyKippState{T}
    D::T          # damage
    D_act::T      # damage that degrades the stress (= D without delay)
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

    ε_eff = effective_tensile_strain(s, T(ctx.p), st.D_act, T(dm.E))

    D = st.D
    if ε_eff > st.ε_min
        n_act = min((ε_eff / st.ε_min)^st.m_p, st.n_f)
        R_s   = dm.rs_factor * kin.dx
        ΔD13  = kin.dt * n_act * dm.cg_factor * c / R_s
        D13   = cbrt(D)
        D13   = max(D13, min(D13 + ΔD13, cbrt(n_act / st.n_f)))
        D     = D13^3
    end

    D_act = delayed_damage(dm, st.D_act, D, kin, ctx.c0)  # also follows when no flaw grows
    return YanGradyKippState(D, D_act, st.ε_min, st.m_p, st.n_f)
end