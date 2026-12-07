# ---------------------------------------------------------------------------- #
#             Collins Plasticity (Collins et al. 2004, miluphcuda)             #
# ---------------------------------------------------------------------------- #
# Strength of YieldPlasticity (see yield_plasticity.jl) and the preset
# CollinsStrength + RadialReturn + EnergySoftening.

"""
    CollinsStrength(; Y0, Ym, μi, μd = 0, Y0d = 0)

Pressure-dependent shear strength (compared with √J2) after Collins et al. (2004) in
the form of Jutzi (2015) and miluphcuda (`COLLINS_PLASTICITY` in src/plasticity.cu):

    p > 0:  Y_i = Y0 + μi p / (1 + μi p / (Ym - Y0)),   Y_d = Y0d + μd p
    p ≤ 0:  Y_i = Y0,                                  Y_d = max(Y0d + p, 0)
    Y_i ← θ Y_i,   Y = min((1 - D) Y_i + D Y_d, Y_i)

The damage enters only through Y: the damage model does not degrade the deviator.
Without a damage model (D = 0) this is the intact Lundborg strength. No hardening.
"""
struct CollinsStrength{T} <: AbstractStrength{T}
    Y0::T           # cohesion of intact material (Pa)
    Ym::T           # limiting strength (Pa)
    μi::T           # friction coefficient, intact
    μd::T           # friction coefficient, damaged
    Y0d::T          # cohesion of damaged material (Pa)
end

function CollinsStrength{T}(; Y0, Ym, μi, μd = 0, Y0d = 0) where {T}
    Ym > Y0 >= 0 || throw(ArgumentError("CollinsStrength: 0 ≤ Y0 < Ym required (Y0 = $Y0, Ym = $Ym)"))
    μi >= 0 && μd >= 0 && Y0d >= 0 || throw(ArgumentError("CollinsStrength: μi, μd, Y0d ≥ 0 required"))
    return CollinsStrength{T}(T(Y0), T(Ym), T(μi), T(μd), T(Y0d))
end
CollinsStrength(; Y0, Ym, μi, kwargs...) =
    CollinsStrength{float(promote_type(typeof(Y0), typeof(Ym), typeof(μi)))}(; Y0, Ym, μi, kwargs...)

@inline damage_degrades_deviator(::CollinsStrength) = false

@inline function yield_strength(s::CollinsStrength, p::T, εp::T, D::T, θ::T) where {T}
    Y0, Ym, μi, μd, Y0d = T(s.Y0), T(s.Ym), T(s.μi), T(s.μd), T(s.Y0d)
    comp = p > zero(T)

    # intact: Lundborg for p > 0, constant cohesion in tension; melting acts on Y_i
    den_i = one(T) + μi * p / (Ym - Y0)
    Yi    = θ * (comp ? Y0 + μi * p / den_i : Y0)
    Hi    = θ * (comp ? μi / den_i^2 : zero(T))

    # damaged: linear friction, in tension slope 1 down to 0 at -Y0d
    tens = !comp && p > -Y0d
    Yd   = comp ? Y0d + μd * p : (tens ? Y0d + p : zero(T))
    Hd   = comp ? μd : (tens ? one(T) : zero(T))

    Y = (one(T) - D) * Yi + D * Yd
    H = (one(T) - D) * Hi + D * Hd
    return Y > Yi ? (Yi, Hi, zero(T)) : (Y, H, zero(T))
end


# ---------------------------------------------------------------------------- #
#                                    Preset                                    #
# ---------------------------------------------------------------------------- #
"""
    CollinsPlasticity(; Y0, Ym, μi, μd = 0, Y0d = 0, e_melt = Inf, flow = RadialReturn())

Collins et al. (2004) strength as in miluphcuda (`COLLINS_PLASTICITY`): `CollinsStrength`
with radial return and, for finite `e_melt`, `EnergySoftening`
(`COLLINS_PLASTICITY_INCLUDE_MELT_ENERGY`). `flow = DilatantFlow(; qψ)` combines it with
the flow rule of Yan et al. instead.
"""
function CollinsPlasticity(; Y0, Ym, μi, μd = 0, Y0d = 0, e_melt = Inf,
                           flow::AbstractFlowRule = RadialReturn())
    strength  = CollinsStrength(; Y0, Ym, μi, μd, Y0d)
    T         = typeof(strength.Y0)
    softening = isinf(e_melt) ? NoSoftening() : EnergySoftening(; e_melt = T(e_melt))
    return YieldPlasticity(strength, flow, softening)
end
