# ---------------------------------------------------------------------------- #
#                   Shear (plastic strain) damage after Ivanov                 #
# ---------------------------------------------------------------------------- #
# Ivanov, Deniem & Neukum (1997), Int. J. Impact Eng. 20, 411; used together with
# the Collins strength model (Collins et al. 2004):
#
#   ΔD_s = Δεp / ε_f(p),      ε_f = max(ε_fb, B (p - p_c))
#
# The damage grows with the plastic strain; the failure strain increases with the
# confining pressure (brittle-ductile transition at p_c). D_s does not scale the
# deviator (`degradation` = 1): it is meant for strength models that contain the
# damage in the yield surface (CollinsPlasticity, LundborgPlasticity). Tension is
# released with (1 - D_s), and D_s = 1 counts as fractured: sheared rubble carries
# no tension (Collins replaces this by its own tensile cap, see `acting_pressure`).
# Δεp comes from the pipeline (increment of `equivalent_plastic_strain` in this
# step), p from the ConstitutiveContext.
#
# The same structure (ΔD = Δεp / ε_f(p, …)) is the damage law of Johnson-Holmquist
# (JH2, ε_f = D1 (P* + T*)^D2) and Johnson-Cook; such a model only needs its own
# failure strain function.
# ---------------------------------------------------------------------------- #
struct ShearDamage{T <: Real} <: AbstractDamage
    ε_fb::T     # minimum failure strain
    B::T        # pressure slope of the failure strain (1/Pa)
    p_c::T      # pressure of the brittle-ductile transition (Pa)
end

"""
    ShearDamage(; ε_fb = 1e-4, B = 1e-11, p_c = 3e8)

Plastic strain damage after Ivanov et al. (1997); defaults are the values used in
iSALE for rock. Combine with a tensile model via `CombinedDamage`.
"""
function ShearDamage(; ε_fb = 1e-4, B = 1e-11, p_c = 3e8)
    ε_fb > 0 || throw(ArgumentError("ShearDamage: ε_fb must be > 0"))
    return ShearDamage(promote(ε_fb, B, p_c)...)
end
ShearDamage{T}(; kwargs...) where {T} = (d = ShearDamage(; kwargs...); ShearDamage{T}(d.ε_fb, d.B, d.p_c))

struct ShearDamageState{T}
    D::T
end

init_state(::ShearDamage{T}) where {T} = ShearDamageState(zero(T))
@inline damage_variable(st::ShearDamageState) = st.D

"Failure strain ε_f(p) = max(ε_fb, B (p - p_c))."
@inline failure_strain(dm::ShearDamage, p::T) where {T} = max(T(dm.ε_fb), T(dm.B) * (p - T(dm.p_c)))

@inline function update_damage(dm::ShearDamage, st::ShearDamageState{S}, s, Δεp, ctx) where {S}
    Δεp > zero(Δεp) || return st
    D = min(st.D + Δεp / failure_strain(dm, ctx.p), one(S))
    return ShearDamageState{S}(S(D))     # keeps the stored precision
end

@inline degradation(::ShearDamage, st::ShearDamageState) = true    # acts through the yield surface

# Tension of shear damaged material: (1 - D_s) p; compression is always transmitted
@inline function degrade_pressure(::ShearDamage, st::ShearDamageState, p)
    p < zero(p) || return p
    return (one(st.D) - st.D) * p
end
@inline is_fractured(::ShearDamage, st::ShearDamageState) = st.D >= one(st.D)
