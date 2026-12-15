# ---------------------------------------------------------------------------- #
#                     Combination of two damage mechanisms                     #
# ---------------------------------------------------------------------------- #
# Rock under impact fails in tension (crack growth, Grady-Kipp) and in shear /
# compression (plastic strain, ShearDamage). Both are tracked separately; the
# models only see the TOTAL damage through the ConstitutiveContext:
#
#   D        = min(D_a + D_b, 1)              (total damage, e.g. in the Collins yield surface)
#   g        = g_a g_b                        (degradation of the deviator)
#   p        = degrade_b(degrade_a(p))        (pressure effects applied in turn,
#                                              no tension once fractured)
#   fractured  if one of both is fractured or the total damage reaches 1
#
# Each part is updated with the same arguments, so any two damage models can be
# combined (nesting gives more than two).
# ---------------------------------------------------------------------------- #
struct CombinedDamage{A <: AbstractDamage, B <: AbstractDamage} <: AbstractDamage
    tensile::A
    shear::B
end

"""
    CombinedDamage(tensile, shear)

Two damage mechanisms in parallel, e.g.
`CombinedDamage(GradyKipp95Damage{T}(...), ShearDamage())`. The total damage is the
sum of both, capped at 1.
"""
CombinedDamage(; tensile, shear) = CombinedDamage(tensile, shear)

# The Grady-Kipp flaws have to move to the device
Adapt.@adapt_structure CombinedDamage

struct CombinedDamageState{SA, SB}
    tensile::SA
    shear::SB
end

init_state(dm::CombinedDamage) = CombinedDamageState(init_state(dm.tensile), init_state(dm.shear))
init_state(dm::CombinedDamage, rng, n_p, V) =
    CombinedDamageState(init_state(dm.tensile, rng, n_p, V), init_state(dm.shear, rng, n_p, V))

function init_states(dm::CombinedDamage, rng, n_p, V)
    a, sa = init_states(dm.tensile, rng, n_p, V)
    b, sb = init_states(dm.shear, rng, n_p, V)
    return CombinedDamage(a, b), [CombinedDamageState(sa[i], sb[i]) for i in 1:n_p]
end

@inline damage_variable(st::CombinedDamageState) =
    min(damage_variable(st.tensile) + damage_variable(st.shear), one(damage_variable(st.tensile)))
@inline strength_damage(st::CombinedDamageState) =
    min(strength_damage(st.tensile) + strength_damage(st.shear), one(strength_damage(st.tensile)))

@inline update_damage(dm::CombinedDamage, st::CombinedDamageState, s, Δεp, ctx) =
    CombinedDamageState(update_damage(dm.tensile, st.tensile, s, Δεp, ctx),
                        update_damage(dm.shear, st.shear, s, Δεp, ctx))

@inline degradation(dm::CombinedDamage, st::CombinedDamageState) =
    degradation(dm.tensile, st.tensile) * degradation(dm.shear, st.shear)

@inline function degrade_pressure(dm::CombinedDamage, st::CombinedDamageState, p)
    p < zero(p) && is_fractured(dm, st) && return zero(p)     # e.g. D_t = D_s = 0.6
    return degrade_pressure(dm.shear, st.shear, degrade_pressure(dm.tensile, st.tensile, p))
end

@inline is_fractured(dm::CombinedDamage, st::CombinedDamageState) =
    is_fractured(dm.tensile, st.tensile) || is_fractured(dm.shear, st.shear) ||
    strength_damage(st) >= one(strength_damage(st))

@inline fractured_max_J(dm::CombinedDamage) = min(fractured_max_J(dm.tensile), fractured_max_J(dm.shear))