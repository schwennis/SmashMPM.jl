# ---------------------------------------------------------------------------- #
#                                 J2Plasticity                                 #
# ---------------------------------------------------------------------------- #
# Von Mises plasticity with linear isotropic hardening (Simo & Hughes 1998, Sec. 2.2)
#       σ_vM ≤ σ_y0 + H εp     ⇔     √J2 ≤ Y = (σ_y0 + H εp) / √3
# as a strength of YieldPlasticity. With radial return the first Newton step of the
# generic return map is the closed form of Simo & Hughes (Box 3.1).

"""
    VonMisesStrength{T}(σ_y0, H)

Pressure independent strength with linear hardening. `σ_y0`, `H` are given in the
von Mises (uniaxial) convention; `yield_strength` returns the shear strength
Y = θ (σ_y0 + H εp) / √3. Damage acts through the deviator degradation.
"""
struct VonMisesStrength{T} <: AbstractStrength{T}
    σ_y0::T         # initial (uniaxial) yield stress
    H::T            # linear hardening modulus (uniaxial)
end

@inline function yield_strength(s::VonMisesStrength, p::T, εp::T, D::T, θ::T) where {T}
    k = θ / sqrt(T(3))
    return k * (T(s.σ_y0) + T(s.H) * εp), zero(T), k * T(s.H)
end

"""
    J2Plasticity(; σ_y0, H = 0)
    J2Plasticity{T}(; σ_y0, H = 0)

Von Mises plasticity with linear isotropic hardening (radial return, no softening).
Alias of `YieldPlasticity{VonMisesStrength{T}, RadialReturn, NoSoftening}`.
"""
const J2Plasticity{T} = YieldPlasticity{VonMisesStrength{T}, RadialReturn, NoSoftening}

J2Plasticity{T}(; σ_y0, H = zero(σ_y0)) where {T} =
    YieldPlasticity(VonMisesStrength{T}(T(σ_y0), T(H)), RadialReturn(), NoSoftening())
J2Plasticity(; σ_y0, H = zero(σ_y0)) = J2Plasticity{float(promote_type(typeof(σ_y0), typeof(H)))}(; σ_y0, H)

"State of J2Plasticity (alias of `PlasticState`; `J2PlasticState(εp)` sets ε_v = Q = 0)."
const J2PlasticState = PlasticState
