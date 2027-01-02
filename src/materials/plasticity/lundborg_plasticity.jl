# ---------------------------------------------------------------------------- #
#                Modified Lundborg Plasticity (Yan et al. 2026)                #
# ---------------------------------------------------------------------------- #
# Strength of YieldPlasticity (see yield_plasticity.jl) and the preset
# LundborgYanStrength (+ DilatantFlow for qψ > 0, + PlasticHeatSoftening for finite Q_melt).

"""
    LundborgYanStrength(; Y0, Ym, μi, μd, degrade_deviator = false)

Smooth (C¹) Lundborg shear strength (compared with √J2) of Yan et al., Icarus 455
(2026) 117080, Eq. (4), with the constraint Y ≤ Y_i of Collins et al. (2004, App. B.3
of the paper):

    Y_i = Y0 + μi p / (1 + μi p / (Ym - Y0)),   0 below the tensile apex
    Y_d = μd p / (1 + μd p / Ym)                 (p > 0, else 0)
    Y   = θ min((1 - D) Y_i + D Y_d, Y_i)

- `Y0`, `Ym`: cohesion and limiting strength (Pa), `0 ≤ Y0 < Ym`.
- `μi`, `μd`: friction coefficients of intact and damaged material.
- `degrade_deviator`: `true` additionally scales the deviator by (1 - D) of the damage
  model (Eq. 14 of the paper read literally, "double damage"). Default `false`.

Tensile branch: Y_i vanishes at p_t = -Y0 (Ym - Y0) / (μi Ym), Y_d at p = 0. No hardening.
"""
struct LundborgYanStrength{T} <: AbstractStrength{T}
    Y0::T
    Ym::T
    μi::T
    μd::T
    degrade_deviator::Bool
end

function LundborgYanStrength{T}(; Y0, Ym, μi, μd, degrade_deviator::Bool = false) where {T}
    Ym > Y0 >= 0 || throw(ArgumentError("LundborgYanStrength: 0 ≤ Y0 < Ym required (Y0 = $Y0, Ym = $Ym)"))
    μi >= 0 && μd >= 0 || throw(ArgumentError("LundborgYanStrength: μi, μd ≥ 0 required"))
    return LundborgYanStrength{T}(T(Y0), T(Ym), T(μi), T(μd), degrade_deviator)
end
LundborgYanStrength(; Y0, Ym, μi, μd, kwargs...) =
    LundborgYanStrength{float(promote_type(typeof(Y0), typeof(Ym), typeof(μi), typeof(μd)))}(; Y0, Ym, μi, μd, kwargs...)

@inline damage_degrades_deviator(s::LundborgYanStrength) = s.degrade_deviator

@inline function yield_strength(s::LundborgYanStrength, p::T, εp::T, D::T, θ::T) where {T}
    Y0, Ym, μi, μd = T(s.Y0), T(s.Ym), T(s.μi), T(s.μd)

    # intact: Lundborg curve, clipped at 0 below the tensile apex (also covers the pole)
    den_i  = one(T) + μi * p / (Ym - Y0)
    Yi_raw = Y0 + μi * p / den_i
    intact = den_i > zero(T) && Yi_raw > zero(T)
    Yi     = intact ? Yi_raw : zero(T)
    Hi     = intact ? μi / den_i^2 : zero(T)

    # damaged: dry friction with the cap Ym, only under compression
    den_d  = one(T) + μd * p / Ym
    comp   = p > zero(T)
    Yd     = comp ? μd * p / den_d : zero(T)
    Hd     = comp ? μd / den_d^2 : zero(T)

    Y = (one(T) - D) * Yi + D * Yd
    H = (one(T) - D) * Hi + D * Hd
    Y, H = Y > Yi ? (Yi, Hi) : (Y, H)
    return θ * Y, θ * H, zero(T)
end


# ---------------------------------------------------------------------------- #
#                                    Preset                                    #
# ---------------------------------------------------------------------------- #
"""
    LundborgPlasticity(; Y0, Ym, μi, μd, qψ = 0, εv_max = log(1.25), p_lim = Inf,
                         Q_melt = Inf, Q0 = 0, degrade_deviator = false)

Modified Lundborg model of Yan et al. (2026): `LundborgYanStrength` with `DilatantFlow`
(`qψ = 0`: radial return) and, for finite `Q_melt`, `PlasticHeatSoftening`.
Basalt (Table 6): `Y0 = 90e6, Ym = 1.5e9, μi = 1.5, μd = 0.8, qψ = 0.256`.

The bulking is capped by default at ε_v = ln 1.25 (dilatant porosity 20 %, modelling
assumption, Yan et al. give no cap); `εv_max = Inf` restores the unbounded flow of the
paper, which runs away under sustained shear (see `DilatantFlow`). `p_lim`: pressure at
which the dilatancy has dropped linearly to zero (Collins 2014), default none.
"""
function LundborgPlasticity(; Y0, Ym, μi, μd, qψ = 0, εv_max = log(1.25), p_lim = Inf, Q_melt = Inf, Q0 = 0,
                            degrade_deviator::Bool = false)
    strength  = LundborgYanStrength(; Y0, Ym, μi, μd, degrade_deviator)
    T         = typeof(strength.Y0)
    flow      = iszero(qψ) ? RadialReturn() : DilatantFlow(; qψ = T(qψ), εv_max = T(εv_max), p_lim = T(p_lim))
    softening = isinf(Q_melt) ? NoSoftening() : PlasticHeatSoftening(; Q_melt = T(Q_melt), Q0 = T(Q0))
    return YieldPlasticity(strength, flow, softening)
end