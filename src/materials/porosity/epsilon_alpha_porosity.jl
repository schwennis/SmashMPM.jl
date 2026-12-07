# ---------------------------------------------------------------------------- #
#                         ε-α porosity compaction model                        #
# ---------------------------------------------------------------------------- #
# Wünnemann, Collins & Melosh (2006), Icarus 180, 514; extended by Collins,
# Melosh & Wünnemann (2011), Int. J. Impact Eng. 38, 434.
#
# Distension α = ρ_s / ρ ≥ 1 (ρ_s matrix density, ρ bulk density). The pores are
# crushed as a function of the volumetric strain ε_v = ln J:
#
#   ε_v ≥ ε_e              α = α0                                   (elastic)
#   ε_X ≤ ε_v < ε_e        α = α0 exp(κ (ε_v - ε_e))                (exponential compaction)
#   ε_c ≤ ε_v < ε_X        α = 1 + (α_X - 1) ((ε_c - ε_v)/(ε_c - ε_X))²   (power law)
#   ε_v < ε_c              α = 1                                    (fully compacted)
#
#   ε_X = ε_e + ln(α_X / α0) / κ,   ε_c = ε_X + 2 (1 - α_X) / (κ α_X)
# (α and dα/dε_v are continuous at ε_X).
#
# Compaction is irreversible: α_{n+1} = min(α_n, α(ε_v)). After unloading the
# material reloads without compaction until it reaches the previous strain again.
#
# Coupling to the rest of the pipeline (nothing else needed):
#   - volumetric_coupling = (α, α, 0): EoS of the matrix at ρ_s = α ρ, bulk pressure
#     p = p_s / α (Carroll & Holt 1972)
#   - the crush work p ΔV is part of the trapezoidal volume work -> heat
#   - strength / damage models see the porous bulk pressure through `ctx.p` and
#     α through `ctx.α`
# Not included: the elastic-regime correction χ = c_e / c_s of Wünnemann et al.
# (α constant for ε_v > ε_e, i.e. χ = 1) and the strength reduction of porous
# material.
# ---------------------------------------------------------------------------- #
struct EpsilonAlphaPorosity{T <: Real} <: AbstractPorosity
    α0::T       # initial distension 1 / (1 - φ0)
    κ::T        # exponential compaction rate
    ε_e::T      # volumetric strain at the onset of compaction (≤ 0)
    α_X::T      # distension at the transition to the power law (1 ≤ α_X ≤ α0)
end

"""
    EpsilonAlphaPorosity(; α0, κ = 0.98, ε_e = 0, α_X = 1)

ε-α compaction (Wünnemann et al. 2006, Collins et al. 2011). `α0 = 1 / (1 - φ0)` for
the initial porosity φ0. With `α_X = 1` (default) the exponential law holds down to
full compaction.
"""
function EpsilonAlphaPorosity(; α0, κ = oftype(float(α0), 0.98), ε_e = zero(float(α0)), α_X = one(float(α0)))
    α0 >= 1          || throw(ArgumentError("EpsilonAlphaPorosity: α0 must be ≥ 1"))
    1 <= α_X <= α0   || throw(ArgumentError("EpsilonAlphaPorosity: 1 ≤ α_X ≤ α0 required"))
    κ > 0            || throw(ArgumentError("EpsilonAlphaPorosity: κ must be > 0"))
    ε_e <= 0         || throw(ArgumentError("EpsilonAlphaPorosity: ε_e must be ≤ 0"))
    return EpsilonAlphaPorosity(promote(α0, κ, ε_e, α_X)...)
end

"State: the current distension."
struct DistensionState{T}
    α::T
end

init_state(por::EpsilonAlphaPorosity) = DistensionState(por.α0)
@inline initial_distension(por::EpsilonAlphaPorosity) = por.α0
@inline distension(st::DistensionState) = st.α
@inline volumetric_coupling(::EpsilonAlphaPorosity, st::DistensionState) = (st.α, st.α, false)

"Crush curve α(ε_v) of the ε-α model (without the irreversibility)."
@inline function crush_curve(por::EpsilonAlphaPorosity, ε::T) where {T}
    α0, κ, ε_e, α_X = T(por.α0), T(por.κ), T(por.ε_e), T(por.α_X)
    ε >= ε_e && return α0
    ε_X = ε_e + log(α_X / α0) / κ
    ε >= ε_X && return α0 * exp(κ * (ε - ε_e))
    ε_c = ε_X + 2 * (one(T) - α_X) / (κ * α_X)
    ε >= ε_c && return one(T) + (α_X - one(T)) * ((ε_c - ε) / (ε_c - ε_X))^2
    return one(T)
end

@inline function update_porosity(por::EpsilonAlphaPorosity, st::DistensionState, kin::Kinematics{T}, J_n, p_n) where {T}
    ε_v = log(max(det(kin.F), eps(T)))          # det F <= 0 only after a CFL violation
    α   = min(T(st.α), crush_curve(por, ε_v))
    return typeof(st)(max(α, one(T)))
end
