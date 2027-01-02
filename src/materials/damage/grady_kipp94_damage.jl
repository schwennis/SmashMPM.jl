# ---------------------------------------------------------------------------- #
#              Grady-Kipp Damage Model, Benz & Asphaug (1994) variant          #
# ---------------------------------------------------------------------------- #
# Benz & Asphaug, Icarus 107 (1994) 98, Sec. 3.3 and 4 (Eqs. 17-20, 23-34, 39).
#
# Difference to the 1995 variant (GradyKipp95Damage): every particle carries
# exactly ONE explicit flaw (its activation threshold). All weaker flaws that
# are not explicit enter statistically as "implicit" flaws with the Grady-Kipp
# rate law (Eq. 19) and a per-particle Weibull coefficient k_i (Eq. 31). Explicit
# and implicit flaws together reproduce the Weibull distribution n(ε) = k ε^m of
# the body (Eq. 28) at every strain, independent of the resolution.
#
# Explicit flaws (once per body, Eq. 23, 24, 26, 27):
#   ε_min = (k V)^(-1/m)                        weakest flaw of the body
#   stretched distribution (Sec. 3.3.2): ε_max / ε_min = `stretch`
#       m_o = ln N / ln(ε_max / ε_min),   k_o = 1 / (ε_min^m_o V)
#   particle i gets  ε_i = (p_i / (k_o V))^(1/m_o) = ε_min p_i^(1/m_o),
#   p_i a random integer in 1..N (N = number of particles of the body).
#   m_o is capped at m: if N^(1/m) already exceeds `stretch` the distribution is
#   not stretched (m_o = m, k_o = k, no implicit flaws below ε_max).
#
# Implicit flaws (Eq. 29-31, 20):
#   k_i = k - 1 / (ε_i^(m - m_o) ε_min^m_o V) = k (1 - (ε_i / ε_min)^(m_o - m)) ≥ 0
#   α_i = 8π c_g^3 k_i / ((m+1)(m+2)(m+3))
#   for ε > ε_max the original k is used ("no explicit flaws to subtract").
#
# Evolution (per particle, only while ε > ε_i), Eq. (34):
#   dD^⅓/dt = [ (c_g / R_s)^3 + ((m+3)/3 α_i^⅓ ε^(m/3))^3 ]^⅓,   D <= 1
#           = c_g / R_s · ∛(1 + ((m+3)/3)^3 A_i ε^m R_s^3),   A_i = α_i / c_g^3
#   The first term is the crack of the explicit flaw (Eq. 17), the second the
#   implicit flaws (Eq. 19). Unlike 1995 there is no cap D <= n_act / n_f: the
#   single explicit crack can destroy the particle completely.
#   R_s = rs_factor Δx: BA94 use 2h, the support radius of the SPH kernel; here
#   the support radius of the quadratic B-spline (1.5 Δx), as in GradyKipp95Damage.
#
# Strain (Eq. 39): BA94 use ε = σ_max,damaged / ((1 - D) E). As in GradyKipp95Damage
# the UNDEGRADED s and p are used (`effective_tensile_strain`): (σ_max(s) - p) / E in
# tension, (σ_max(s) - p / (1 - D_act)) / E in compression. This is identical when deviator
# and tension are degraded and stays correct for yield surfaces that contain D.
#
# Stress degradation (Eq. 14): deviator and tension scaled with (1 - D), compression
# unchanged. Optional delayed damage: the acting damage D_act follows D with a bounded rate
# (`delayed_damage` in tensile_damage_helpers.jl). The delay and the "fractured"
# bookkeeping (D_frac, J_max) are the same as in GradyKipp95Damage.
#
# Storage: the per-particle data are two scalars (ε_i and ln A_i) in the state,
# no flaw array. The model itself is isbits; init_states returns a copy that holds
# ε_max of the body.
#
# Precision: k ~ 1e39 and ε^m ~ 1e-40 are outside of Float32, so the implicit term
# is evaluated as exp(ln A_i + m ln ε + 3 ln R_s + 3 ln((m+3)/3)), all O(100).
struct GradyKipp94Damage{T} <: AbstractDamage
    E::T                    # Young's modulus
    m::Float64              # Weibull exponent
    k::Float64              # Weibull coefficient (1/m^3)
    stretch::Float64        # requested ε_max / ε_min of the explicit flaws (Sec. 3.3.2)
    cg_factor::T            # crack growth speed c_g = cg_factor * c_l
    rs_factor::T            # growth length R_s = rs_factor * dx
    D_frac::T               # D_act >= D_frac: particle counts as fractured
    J_max::T                # upper bound of det F for fractured particles
    tau_c::T                # delayed damage: 1 / (maximum rate of D_act) in s
    a::T                    # delayed damage: sharpness of the rate limit
    min_cells::T            # lower bound of the delay, τ >= min_cells * dx / c0
    logA::T                 # ln(8π k / ((m+1)(m+2)(m+3))): implicit flaws for ε > ε_max
    ε_max::T                # largest explicit threshold of the body (set by init_states)
end

"""
    GradyKipp94Damage{T}(; E, m, k, stretch = 10, cg_factor = 0.4, rs_factor = 1.5,
                         D_frac = 0.99, J_max = 10, tau_c = 0, a = 10,
                         min_cells = tau_c > 0 ? 1 / cg_factor : 0)

Grady-Kipp damage in the original variant of Benz & Asphaug (1994): one explicit
flaw per particle plus implicit sub-particle flaws with a per-particle Weibull
coefficient k_i, so that explicit and implicit flaws add up to n(ε) = k ε^m.

`stretch` is the spread ε_max / ε_min of the explicit thresholds (BA94 Sec. 3.3.2,
they recommend ≈ 10 for hypervelocity impacts). With N particles the explicit
exponent is m_o = ln N / ln(stretch), capped at m (`stretch = 1`: no stretching).

`rs_factor`, `cg_factor`, `D_frac`, `J_max` and the delayed damage (`tau_c`, `a`,
`min_cells`) have the same meaning as in [`GradyKipp95Damage`](@ref).
For basalt BA94 (Tables II, III) use E = 53.1 GPa, m = 8.5, k = 5e28 cm⁻³ = 5e34 m⁻³.

The explicit flaws are drawn when the body is built (`init_states`).
"""
function GradyKipp94Damage{T}(; E, m, k, stretch = 10.0, cg_factor = 0.4, rs_factor = 1.5,
                              D_frac = 0.99, J_max = 10.0, tau_c = 0.0, a = 10.0,
                              min_cells = tau_c > 0 ? 1 / cg_factor : 0.0, ε_max = Inf) where {T}
    check_delay("GradyKipp94Damage", tau_c, a, min_cells)
    stretch >= 1 || throw(ArgumentError("GradyKipp94Damage: stretch = ε_max/ε_min must be ≥ 1, got $stretch"))
    m, k = Float64(m), Float64(k)
    logA = log(8π * k / ((m + 1) * (m + 2) * (m + 3)))    # in Float64, k > floatmax(Float32)
    return GradyKipp94Damage{T}(T(E), m, k, Float64(stretch), T(cg_factor), T(rs_factor),
                                T(D_frac), T(J_max), T(tau_c), T(a), T(min_cells), T(logA), T(ε_max))
end

struct GradyKipp94State{T}
    D::T                # crack density (damage variable)
    D_act::T            # damage that degrades the stress (= D without delay)
    ε_th::T             # activation strain of the explicit flaw ε_i (Inf: flawless)
    logA::T             # ln A_i = ln(8π k_i / ((m+1)(m+2)(m+3))) of the implicit flaws (-Inf: none)
end

# State without delay (D_act = D)
GradyKipp94State(D::T, ε_th::Real, logA::Real) where {T<:Real} = GradyKipp94State(D, D, T(ε_th), T(logA))


# Flawless state, used for type inference: never activated
init_state(::GradyKipp94Damage{T}) where {T} = GradyKipp94State(zero(T), zero(T), T(Inf), T(-Inf))

# ε_max depends on the whole body and is stored in the model
init_state(::GradyKipp94Damage, rng, n_p, V) =
    error("GradyKipp94Damage: ε_max belongs to the whole body, " *
          "use init_states / initial_material_states instead of a per-particle initialization.")

"""
    init_states(dm::GradyKipp94Damage, rng, n_p, V) -> (dm_body, states)

Assigns every particle its explicit flaw ε_i = ε_min p_i^(1/m_o) (BA94 Eq. 24 with
the stretched constants of Eqs. 26, 27) and the coefficient k_i of its implicit
flaws (Eq. 31). Returns the model with ε_max of this body and the particle states.
"""
function init_states(dm::GradyKipp94Damage{T}, rng, n_p::Integer, V::Real) where {T}
    m, ε_min, m_o, ε_max = explicit_flaw_parameters(dm, n_p, V)
    logA  = Float64(dm.logA)
    inv_mo = 1 / m_o
    states = Vector{GradyKipp94State{T}}(undef, n_p)
    for i in 1:n_p
        p   = rand(rng, 1:n_p)                       # random integer 1..N (with repetitions)
        ε_i = ε_min * p^inv_mo
        # k_i / k = 1 - (ε_i / ε_min)^(m_o - m); 0 for the weakest flaw or m_o = m
        logA_i = logA + log1p(-(ε_i / ε_min)^(m_o - m))
        states[i] = GradyKipp94State(zero(T), zero(T), T(ε_i), T(logA_i))
    end
    dm_body = GradyKipp94Damage{T}(dm.E, dm.m, dm.k, dm.stretch, dm.cg_factor, dm.rs_factor,
                                   dm.D_frac, dm.J_max, dm.tau_c, dm.a, dm.min_cells, dm.logA, T(ε_max))
    return dm_body, states
end

"""
    explicit_flaw_parameters(dm::GradyKipp94Damage, N, V) -> (m, ε_min, m_o, ε_max)

Weibull parameters of the explicit flaws of a body with N particles and volume V
(BA94 Eqs. 23, 26): ε_min = (kV)^(-1/m), m_o = min(m, ln N / ln stretch),
ε_max = ε_min N^(1/m_o).
"""
function explicit_flaw_parameters(dm::GradyKipp94Damage, N::Integer, V::Real)
    m     = dm.m
    ε_min = (dm.k * Float64(V))^(-1 / m)
    m_o   = (N == 1 || dm.stretch == 1) ? m : min(m, log(N) / log(dm.stretch))
    ε_max = ε_min * Float64(N)^(1 / m_o)
    return m, ε_min, m_o, ε_max
end


damage_variable(st::GradyKipp94State) = st.D
@inline strength_damage(st::GradyKipp94State) = st.D_act

# Eq. (14): deviator and tension scaled with (1 - D_act), compression unchanged.
# Fractured particles carry no tension at all (see GradyKipp95Damage).
@inline degradation(::GradyKipp94Damage, st::GradyKipp94State) = one(st.D_act) - st.D_act
@inline is_fractured(dm::GradyKipp94Damage, st::GradyKipp94State) = st.D_act >= dm.D_frac
@inline function degrade_pressure(dm::GradyKipp94Damage, st::GradyKipp94State, p)
    p < zero(p) || return p
    return is_fractured(dm, st) ? zero(p) : (one(st.D_act) - st.D_act) * p
end
@inline fractured_max_J(dm::GradyKipp94Damage) = dm.J_max


# s is the UNDEGRADED deviator of t_{n+1}, ctx.p the undegraded pressure (see header).
@inline function update_damage(dm::GradyKipp94Damage, st::GradyKipp94State{T}, s, Δεp, ctx) where {T}
    kin, c = ctx.kin, T(ctx.c)

    ε = effective_tensile_strain(s, T(ctx.p), st.D_act, T(dm.E))

    D = st.D
    if ε > st.ε_th                                   # explicit flaw active (also false for NaN)
        m    = T(dm.m)
        R_s  = T(dm.rs_factor) * T(kin.dx)
        c_g  = T(dm.cg_factor) * c
        # implicit flaws of the particle, beyond the largest explicit flaw the full k
        logA = ε > dm.ε_max ? T(dm.logA) : st.logA
        # ((m+3)/3)^3 A ε^m R_s^3, i.e. (implicit rate / explicit rate)^3 of Eq. (34)
        x    = exp(logA + m * log(ε) + 3 * log(R_s) + 3 * log((m + 3) / 3))
        ΔD13 = T(kin.dt) * c_g / R_s * cbrt(one(T) + x)
        D    = min(cbrt(D) + ΔD13, one(T))^3         # damage never heals, D <= 1
    end

    D_act = delayed_damage(dm, st.D_act, D, kin, ctx.c0)  # also follows when the flaw is not active
    return GradyKipp94State(D, D_act, st.ε_th, st.logA)
end