# ---------------------------------------------------------------------------- #
#             Collins Plasticity (Collins et al. 2004, miluphcuda)             #
# ---------------------------------------------------------------------------- #
# Strength of YieldPlasticity (see yield_plasticity.jl) and the preset
# CollinsStrength + RadialReturn (+ EnergySoftening for finite e_melt).
#
# Port of COLLINS_PLASTICITY (+ COLLINS_PLASTICITY_INCLUDE_MELT_ENERGY, FRAGMENTATION)
# of miluphcuda, src/plasticity.cu, `plasticityModel`:
#
#   miluphcuda                                   SmashMPM
#   y_i, y_d, y = min((1-D) y_i + D y_d, y_i)    yield_strength(::CollinsStrength, …)
#   y_i *= 1 - e/e_melt                          EnergySoftening (θ, acts on Y_i only)
#   mises_f = y / √J2,  S *= mises_f             return_map of YieldPlasticity (radial
#                                                return, first Newton step is exact)
#   ep += (1 - f) √(3 J2) / (3 G)                εp += Δλ / √3, the same increment
#   negative-pressure cap, p_t = max(y_0_d,      acting_pressure(::CollinsStrength, …),
#   tensile_pressure_limit), REPLACES the        replaces degrade_pressure of the damage
#   (1 - D) p of Grady-Kipp (pressure.cu,        model in every place of the pipeline
#   stress.cu, internal_forces.cu)
#
# The damage enters only through Y (and the tensile cap): `damage_degrades_deviator`
# is false, so the damage model does not scale the deviator a second time.
#
# Not ported: LOW_DENSITY_WEAKENING (reduces y_0_d with ρ/ρ0; needs the density in
# `yield_strength`), COLLINS_PLASTICITY_SIMPLE.
# ---------------------------------------------------------------------------- #

"""
    CollinsStrength(; Y0, Ym, μi, μd = 0, Y0d = 0, tensile_pressure_limit = 0)

Pressure dependent shear strength (compared with √J2) after Collins et al. (2004) in
the form of Jutzi (2015) and miluphcuda (`COLLINS_PLASTICITY` in src/plasticity.cu):

    intact:   Y_i = Y0 + μi p / (1 + μi p / (Ym - Y0))   (p > 0)
              Y_i = Y0                                  (p ≤ 0, constant cohesion)
    damaged:  Y_d = Y0d + μd p                          (p > 0)
              Y_d = max(Y0d + p, 0)                     (p ≤ 0, slope 1, zero at -Y0d)
    Y_i ← θ Y_i,   Y = min((1 - D) Y_i + D Y_d, Y_i)

- `Y0`, `Ym`: cohesion and limiting strength of intact material (Pa), `0 ≤ Y0 < Ym`
  (miluphcuda: `cohesion`, `yield_stress`)
- `μi`, `μd`: friction coefficients, intact and damaged
  (miluphcuda: `tan(friction_angle)`, `tan(friction_angle_damaged)`)
- `Y0d`: cohesion of damaged material (Pa) (miluphcuda: `cohesion_damaged`)
- `tensile_pressure_limit`: residual isotropic tension that fully damaged material
  can hold without shear strength (Pa, ≥ 0), see `acting_pressure`

The thermal softening θ (melt energy) acts on Y_i; through Y ≤ Y_i it also bounds the
damaged branch, molten material has Y = 0. No hardening.
"""
struct CollinsStrength{T} <: AbstractStrength{T}
    Y0::T           # cohesion of intact material (Pa)
    Ym::T           # limiting strength of intact material (Pa)
    μi::T           # friction coefficient, intact
    μd::T           # friction coefficient, damaged
    Y0d::T          # cohesion of damaged material (Pa)
    p_tl::T         # tensile_pressure_limit (Pa, magnitude)
end

function CollinsStrength{T}(; Y0, Ym, μi, μd = 0, Y0d = 0, tensile_pressure_limit = 0) where {T}
    Ym > Y0 >= 0 || throw(ArgumentError("CollinsStrength: 0 ≤ Y0 < Ym required (Y0 = $Y0, Ym = $Ym)"))
    μi >= 0 && μd >= 0 || throw(ArgumentError("CollinsStrength: μi, μd ≥ 0 required"))
    Y0d >= 0 || throw(ArgumentError("CollinsStrength: Y0d ≥ 0 required"))
    tensile_pressure_limit >= 0 ||
        throw(ArgumentError("CollinsStrength: tensile_pressure_limit ≥ 0 required (a magnitude in Pa)"))
    return CollinsStrength{T}(T(Y0), T(Ym), T(μi), T(μd), T(Y0d), T(tensile_pressure_limit))
end
# precision from the mandatory parameters (Y0, Ym, μi), the optional ones follow
CollinsStrength(; Y0, Ym, μi, kwargs...) =
    CollinsStrength{float(promote_type(typeof(Y0), typeof(Ym), typeof(μi)))}(; Y0, Ym, μi, kwargs...)

@inline damage_degrades_deviator(::CollinsStrength) = false

@inline function yield_strength(s::CollinsStrength, p::T, εp::T, D::T, θ::T) where {T}
    Y0, Ym, μi, μd, Y0d = T(s.Y0), T(s.Ym), T(s.μi), T(s.μd), T(s.Y0d)
    comp = p > zero(T)

    # intact: Lundborg for p > 0, constant cohesion in tension; melting acts on Y_i only
    den_i = one(T) + μi * p / (Ym - Y0)
    Yi    = θ * (comp ? Y0 + μi * p / den_i : Y0)
    Hi    = θ * (comp ? μi / den_i^2 : zero(T))

    # damaged: linear friction, in tension slope 1 down to 0 at p = -Y0d
    tens = !comp && p > -Y0d
    Yd   = comp ? Y0d + μd * p : (tens ? Y0d + p : zero(T))
    Hd   = comp ? μd : (tens ? one(T) : zero(T))

    # weighted mean, always limited to the intact value (brittle-ductile transition)
    Y = (one(T) - D) * Yi + D * Yd
    H = (one(T) - D) * Hi + D * Hd
    return Y > Yi ? (Yi, Hi, zero(T)) : (Y, H, zero(T))
end

"""
    acting_pressure(::CollinsStrength, dm, dm_state, p)

Negative-pressure cap of miluphcuda (COLLINS_PLASTICITY + FRAGMENTATION). It REPLACES
the (1 - D) p degradation of the damage model, which would otherwise act twice:

    p_t = max(Y0d, tensile_pressure_limit)
    p ≥ -p_t:  p                          (tension the damaged material can hold)
    p < -p_t:  min((1 - D) p, -p_t)       (released by (1 - D), but never beyond -p_t)

D is the damage acting on the strength (`strength_damage`), fractured particles count
as D = 1. With `Y0d = tensile_pressure_limit = 0` this is the Grady-Kipp degradation
(1 - D) p for p < 0, and fractured particles carry no tension.

The yield surface is evaluated with this pressure: for p < -p_t both Y_d = 0 and
Y_i = Y0 do not depend on p, so Y is the same as with the raw pressure of miluphcuda.
"""
@inline function acting_pressure(s::CollinsStrength, dm, dm_st, p::T) where {T}
    p_t = max(T(s.Y0d), T(s.p_tl))
    p >= -p_t && return p
    D = is_fractured(dm, dm_st) ? one(T) : clamp(T(strength_damage(dm_st)), zero(T), one(T))
    return min((one(T) - D) * p, -p_t)
end


# ---------------------------------------------------------------------------- #
#                                    Preset                                    #
# ---------------------------------------------------------------------------- #
"""
    CollinsPlasticity(; Y0, Ym, μi, μd = 0, Y0d = 0, tensile_pressure_limit = 0,
                        e_melt = Inf, flow = RadialReturn())

Collins et al. (2004) strength as in miluphcuda (`COLLINS_PLASTICITY`): `CollinsStrength`
with radial return and, for finite `e_melt`, `EnergySoftening`
(`COLLINS_PLASTICITY_INCLUDE_MELT_ENERGY`, θ = 1 - e/e_melt on Y_i).
`flow = DilatantFlow(; qψ)` combines it with the flow rule of Yan et al. instead.

Basalt of the miluphcuda example (examples/impact/material.cfg):
`CollinsPlasticity(; Y0 = 1e5, Ym = 1.5e9, μi = tan(0.98), μd = tan(0.675))`.
"""
function CollinsPlasticity(; Y0, Ym, μi, μd = 0, Y0d = 0, tensile_pressure_limit = 0, e_melt = Inf,
                           flow::AbstractFlowRule = RadialReturn())
    strength  = CollinsStrength(; Y0, Ym, μi, μd, Y0d, tensile_pressure_limit)
    T         = typeof(strength.Y0)
    softening = isinf(e_melt) ? NoSoftening() : EnergySoftening(; e_melt = T(e_melt))
    return YieldPlasticity(strength, flow, softening)
end