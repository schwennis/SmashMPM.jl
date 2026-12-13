# ---------------------------------------------------------------------------- #
#                 YieldPlasticity: strength × flow rule × softening            #
# ---------------------------------------------------------------------------- #
# All strength models of this package have a yield condition of the form
#
#       f(σ) = τ - Y(p, εp, D, θ) ≤ 0,     τ = √J2 = ‖s‖ / √2,   p > 0 in compression
#
# (von Mises with hardening, Drucker-Prager, Lundborg, Collins et al., Johnson-Cook, …).
# They differ only in three independent parts, which are separate components:
#
#   strength    ::AbstractStrength          Y and its derivatives ∂Y/∂p, ∂Y/∂εp
#                 VonMisesStrength            Y = (σ_y0 + H εp) / √3          (j2_plasticity.jl)
#                 CollinsStrength             Collins et al. 2004, miluphcuda (collins_plasticity.jl)
#                 LundborgYanStrength         Yan et al. 2026                 (lundborg_plasticity.jl)
#   flow        ::AbstractFlowRule          plastic potential ψ = τ - qψ p
#                 RadialReturn                qψ = 0: deviatoric flow, pressure unchanged
#                 DilatantFlow                qψ > 0: plastic volume increase (bulking), Yan et al. Eq. 5
#   softening   ::AbstractThermalSoftening  factor θ ∈ [0, 1] of the strength
#                 NoSoftening                 θ = 1
#                 PlasticHeatSoftening        θ = 1 - (Q0 + Q) / Q_melt, Q: plastic heat (Yan et al.)
#                 EnergySoftening             θ = 1 - e / e_melt (Jutzi 2015, miluphcuda)
#
# CONVENTION: Y is always the SHEAR strength compared with √J2. A von Mises yield
# stress σ_y corresponds to Y = σ_y / √3 (VonMisesStrength does this conversion).
#
# One return map for every combination (Simo & Hughes 1998 Box 3.1, generalized to
# non-associated pressure dependent flow as in de Souza Neto et al. 2008, Ch. 8):
#
#   s = (τ / τ*) s*,   τ = τ* - G Δλ,   p = p* + K qψ Δλ,   εp = εp_n + β Δλ
#   r(Δλ)  = τ* - G Δλ - Y(p* + K qψ Δλ, εp_n + β Δλ) = 0
#   r'(Δλ) = -(G + K qψ ∂Y/∂p + β ∂Y/∂εp),            β = √(1/3 + 2/9 qψ²)
#
# ONE scalar equation on the bracket [0, τ*/G] (r(0) > 0, r(τ*/G) = -Y ≤ 0), solved by
# a safeguarded Newton iteration (bisection whenever a step leaves the bracket: kinks
# of Y at the tensile apex or p = 0, strong softening). For linear hardening and for Y
# independent of εp and p (Collins with radial return) the first step is exact.
#
# The plastic volume strain ε_v = ln J_p enters the EoS through `volumetric_coupling`
# (ρ_e = J_p ρ), the pipeline then re-evaluates the pressure with it.
# ---------------------------------------------------------------------------- #

abstract type AbstractStrength{T} end
abstract type AbstractFlowRule end
abstract type AbstractThermalSoftening end


# ---------------------------------------------------------------------------- #
#                               Strength interface                             #
# ---------------------------------------------------------------------------- #
"""
    yield_strength(strength, p, εp, D, θ) -> (Y, ∂Y/∂p, ∂Y/∂εp)

Shear strength Y (compared with τ = √J2) at pressure `p`, equivalent plastic strain
`εp`, damage `D` and thermal softening factor `θ`, with its two derivatives. All
arguments have the precision of the computation.
"""
@inline yield_strength(strength::AbstractStrength, p, εp, D, θ) = _not_implemented(:yield_strength, strength)

"""
    damage_degrades_deviator(strength) -> Bool

`false` if the strength contains the damage itself (then the damage model must not
scale the deviator again). Default: `true`.
"""
@inline damage_degrades_deviator(::AbstractStrength) = true

"""
    acting_pressure(strength, dm, dm_state, p) -> p_acting

Acting pressure (see the plasticity interface). Default: `degrade_pressure` of the
damage model; `CollinsStrength` replaces it by the negative-pressure cap of miluphcuda.
"""
@inline acting_pressure(::AbstractStrength, dm, dm_state, p) = degrade_pressure(dm, dm_state, p)


# ---------------------------------------------------------------------------- #
#                              Thermal softening                               #
# ---------------------------------------------------------------------------- #
"No thermal softening, θ = 1."
struct NoSoftening <: AbstractThermalSoftening end

"Thermal softening with the accumulated plastic heat Q per unit mass: θ = 1 - (Q0 + Q)/Q_melt."
struct PlasticHeatSoftening{T} <: AbstractThermalSoftening
    Q_melt::T       # specific plastic heat at melting (J/kg)
    Q0::T           # initial specific heat (J/kg), e.g. from the initial temperature
end
function PlasticHeatSoftening(; Q_melt, Q0 = zero(Q_melt))
    Q_melt > 0 || throw(ArgumentError("PlasticHeatSoftening: Q_melt > 0 required"))
    T = float(promote_type(typeof(Q_melt), typeof(Q0)))
    return PlasticHeatSoftening{T}(T(Q_melt), T(Q0))
end

"Thermal softening with the specific internal energy e: θ = 1 - e/e_melt (e ≤ 0: θ = 1)."
struct EnergySoftening{T} <: AbstractThermalSoftening
    e_melt::T       # specific melt energy (J/kg)
end
function EnergySoftening(; e_melt)
    e_melt > 0 || throw(ArgumentError("EnergySoftening: e_melt > 0 required"))
    return EnergySoftening(float(e_melt))
end

"""
    softening_factor(softening, pl_state, ctx, T) -> θ ∈ [0, 1]

Evaluated once per step with the state of t_n (fixed during the return map).
"""
@inline softening_factor(::NoSoftening, st, ctx, ::Type{T}) where {T} = one(T)
@inline softening_factor(sf::PlasticHeatSoftening, st, ctx, ::Type{T}) where {T} =
    clamp(one(T) - (T(sf.Q0) + T(st.Q)) / T(sf.Q_melt), zero(T), one(T))
@inline softening_factor(sf::EnergySoftening, st, ctx, ::Type{T}) where {T} =
    clamp(one(T) - max(T(ctx.e), zero(T)) / T(sf.e_melt), zero(T), one(T))


# ---------------------------------------------------------------------------- #
#                                 Flow rules                                   #
# ---------------------------------------------------------------------------- #
"Deviatoric flow (qψ = 0): s is scaled back onto the yield surface, p unchanged."
struct RadialReturn <: AbstractFlowRule end

"""
    DilatantFlow(; qψ, εv_max = Inf, p_lim = Inf)

Non-associated flow with the plastic potential ψ = τ - qψ p (Yan et al. 2026, Eq. 5, 6).
The plastic volume strain ε_v = ln J_p is stored and enters the EoS via ρ_e = J_p ρ.

Bulking has to be bounded, otherwise it feeds itself: at fixed total volume J_p raises
ρ_e, the EoS pressure, the frictional strength Y(p) and with it the next plastic step
(isochoric shear of one particle: J_p = 12.7, p = 4300 GPa at γ = 10; fragment clouds
of an impact: e → -10⁸ MJ/kg). The coefficient of a step is

    qψ_eff = qψ (1 - p/p_lim)   for 0 < p < p_lim, ε_v < εv_max and θ > 0, otherwise 0

- `εv_max`: cap of ln J_p (maximum bulking ln(1/(1 - φ_max)) for a dilatant porosity
  φ_max). The step that reaches it is split exactly, afterwards the flow is isochoric.
- `p_lim`:  pressure at which the grains are crushed instead of riding over each other
  (Collins 2014: bulking decreases with pressure and stops at a limit pressure).
- no bulking without grain contact (p ≤ 0: tension, fragment clouds; with Y ≈ 0 every
  step would be a full return and ε_v would grow with every step of shear noise) and
  in molten material (θ = 0).
"""
struct DilatantFlow{T} <: AbstractFlowRule
    qψ::T           # dilatancy coefficient
    εv_max::T       # upper bound of the plastic volume strain ln J_p
    p_lim::T        # pressure at which the dilatancy has dropped (linearly) to zero
end
function DilatantFlow(; qψ, εv_max = Inf, p_lim = Inf)
    qψ >= 0 || throw(ArgumentError("DilatantFlow: qψ ≥ 0 required"))
    εv_max >= 0 || throw(ArgumentError("DilatantFlow: εv_max ≥ 0 required"))
    p_lim > 0 || throw(ArgumentError("DilatantFlow: p_lim > 0 required"))
    T = float(promote_type(typeof(qψ), typeof(εv_max), typeof(p_lim)))
    return DilatantFlow{T}(T(qψ), T(εv_max), T(p_lim))
end

"""
    dilatancy(flow, st, p, θ, T) -> qψ_eff

Effective dilatancy coefficient of this step at the trial pressure `p` and the
softening factor `θ` (both fixed during the return map).
"""
@inline dilatancy(::RadialReturn, st, p, θ, ::Type{T}) where {T} = zero(T)
@inline function dilatancy(fl::DilatantFlow, st, p, θ, ::Type{T}) where {T}
    active = p > zero(T) && θ > zero(T) && T(st.eps_v) < T(fl.εv_max)
    return active ? T(fl.qψ) * max(one(T) - T(p) / T(fl.p_lim), zero(T)) : zero(T)
end

"Room of the plastic volume strain up to the cap of the flow rule."
@inline volume_room(::RadialReturn, st, ::Type{T}) where {T} = T(Inf)
@inline volume_room(fl::DilatantFlow, st, ::Type{T}) where {T} = max(T(fl.εv_max) - T(st.eps_v), zero(T))


# ---------------------------------------------------------------------------- #
#                          Composite plasticity model                          #
# ---------------------------------------------------------------------------- #
"""
    YieldPlasticity(strength; flow = RadialReturn(), softening = NoSoftening())

Plasticity with the yield condition √J2 ≤ Y(p, εp, D, θ), assembled from a strength
model, a flow rule and a thermal softening law. Presets: `J2Plasticity`,
`CollinsPlasticity`, `LundborgPlasticity`.
"""
struct YieldPlasticity{S <: AbstractStrength, R <: AbstractFlowRule, TS <: AbstractThermalSoftening} <: AbstractPlasticity
    strength::S
    flow::R
    softening::TS
end
YieldPlasticity(strength::AbstractStrength; flow::AbstractFlowRule = RadialReturn(),
                softening::AbstractThermalSoftening = NoSoftening()) =
    YieldPlasticity(strength, flow, softening)

@inline damage_degrades_deviator(pl::YieldPlasticity) = damage_degrades_deviator(pl.strength)
@inline acting_pressure(pl::YieldPlasticity, dm::AbstractDamage, dm_state, p) = acting_pressure(pl.strength, dm, dm_state, p)

"""
    PlasticState(eps_p, eps_v = 0, Q = 0)

State of `YieldPlasticity`: equivalent plastic strain, plastic volume strain ln J_p
(DilatantFlow only) and plastic heat per unit mass (for PlasticHeatSoftening).
"""
struct PlasticState{T}
    eps_p::T        # equivalent plastic strain √(2/3 Δε^p : Δε^p), accumulated
    eps_v::T        # plastic volume strain ln J_p, accumulated
    Q::T            # plastic heat per unit mass (J/kg)
end
PlasticState(eps_p::T) where {T <: Real} = PlasticState(eps_p, zero(T), zero(T))

init_state(::YieldPlasticity{<:AbstractStrength{T}}) where {T} = PlasticState(zero(T))
@inline equivalent_plastic_strain(st::PlasticState) = st.eps_p
@inline damage_variable(::PlasticState) = false

# Dilatancy: the EoS sees the elastic density J_p ρ, J_p = exp(ε_v). Radial return never
# changes the volume -> statically neutral (no exp, no second EoS call).
@inline volumetric_coupling(pl::YieldPlasticity, st::PlasticState) = flow_volume_coupling(pl.flow, st)
@inline flow_volume_coupling(::RadialReturn, st) = (true, true, false)
@inline flow_volume_coupling(::DilatantFlow, st) = (exp(st.eps_v), true, false)


# ---------------------------------------------------------------------------- #
#                                Return mapping                                #
# ---------------------------------------------------------------------------- #
const RETURN_MAP_MAX_ITER = 50     # bound for the GPU; Newton needs 1-4 steps

@inline function return_map(pl::YieldPlasticity, st::PlasticState{S}, s_tr::SMatrix{3, 3, T, 9},
                            G_el, ctx) where {S, T}
    G    = T(G_el)
    p_tr = T(ctx.p)
    D    = clamp(T(ctx.D), zero(T), one(T))
    εp_n = T(st.eps_p)
    θ    = softening_factor(pl.softening, st, ctx, T)     # state of t_n, fixed during the step

    # 1. Trial check (Y < 0 is treated as 0)
    τ_tr = norm(s_tr) / sqrt(T(2))
    Y, H_p, H_ε = yield_strength(pl.strength, p_tr, εp_n, D, θ)
    τ_tr - max(Y, zero(T)) > zero(T) || return s_tr, st   # elastic step: (•)_{n+1} = (•)_tr

    # 2. Safeguarded Newton iteration on Δλ
    #    Dilatancy only under compression, below p_lim, not molten and below the cap (see
    #    DilatantFlow). The step is split exactly at the cap: up to Δλ_c = room / qψ the flow
    #    is dilatant (p rises by K qψ Δλ, Δεp = β Δλ), beyond it isochoric (Δεp = β0 Δλ).
    qψ  = dilatancy(pl.flow, st, p_tr, θ, T)
    Kq  = qψ > zero(T) ? T(ctx.K) * qψ : zero(T)           # ctx.K is only read with dilatancy
    β   = sqrt(one(T) / 3 + T(2) / 9 * qψ^2)                # dilatant part
    β0  = sqrt(one(T) / 3)                                  # isochoric part
    Δλc = qψ > zero(T) ? volume_room(pl.flow, st, T) / qψ : T(Inf)
    p_of(x)  = p_tr + Kq * min(x, Δλc)
    εp_of(x) = εp_n + β * min(x, Δλc) + β0 * max(x - Δλc, zero(T))

    lo, hi = zero(T), τ_tr / G
    Δλ  = zero(T)
    r   = τ_tr - Y
    dr  = -(G + Kq * H_p + β * H_ε)
    tol = 16 * eps(T) * τ_tr
    for _ in 1:RETURN_MAP_MAX_ITER
        Δλ_new = Δλ - r / dr
        Δλ = lo <= Δλ_new <= hi ? Δλ_new : (lo + hi) / 2      # also catches NaN and dr ≥ 0
        Y, H_p, H_ε = yield_strength(pl.strength, p_of(Δλ), εp_of(Δλ), D, θ)
        positive = Y > zero(T)
        r  = τ_tr - G * Δλ - (positive ? Y : zero(T))
        abs(r) <= tol && break
        r > zero(T) ? (lo = Δλ) : (hi = Δλ)
        hi - lo <= eps(T) * hi && break
        dr = -(G + (positive ? (Δλ < Δλc ? Kq * H_p + β * H_ε : β0 * H_ε) : zero(T)))
    end

    # 3. Update: deviator, pressure (only for the heat; the stored pressure comes from
    #    the EoS at ρ_e = J_p ρ), plastic strains and heat σ : Δε^p = Δλ τ - qψ Δλ_d p
    #    per unit mass (Yan et al. Eq. 40, Δλ_d: dilatant part). Non-associated dilatancy
    #    under high pressure may do negative work -> heat ≥ 0.
    τ   = max(τ_tr - G * Δλ, zero(T))
    s   = (τ / τ_tr) * s_tr
    Δλd = min(Δλ, Δλc)
    p   = p_of(Δλ)
    ΔQ  = max(Δλ * τ - qψ * Δλd * p, zero(T)) / T(ctx.ρ)
    εv  = T(st.eps_v) + qψ * Δλd                             # ≤ εv_max by construction
    return s, PlasticState{S}(S(εp_of(Δλ)), S(εv), S(T(st.Q) + ΔQ))   # keeps the stored precision
end