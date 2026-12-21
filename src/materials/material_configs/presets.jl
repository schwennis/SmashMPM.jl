# ---------------------------------------------------------------------------- #
#                         Component selection of the configs                   #
# ---------------------------------------------------------------------------- #
# The material configs (Basalt, Iron, ...) take every component in one of two forms:
#
#   a constructor (type or preset function), e.g. eos = MurnaghanEOS,
#       plasticity = LundborgPlasticity: the component with the parameters of
#       THIS material
#   a ready-made instance, e.g. plasticity = J2Plasticity(σ_y0 = 2.5e8, H = 1e9):
#       used as it is
#
# A tuple of two damage constructors (tensile, shear) combines them:
# damage = (GradyKipp95Damage, ShearDamage) is CombinedDamage of both presets.
# ---------------------------------------------------------------------------- #
"""
    component(choice, C, what, presets...)

`choice` itself if it is a ready-made component (`choice isa C`), otherwise the
preset `make()` of the first `constructor => make` in `presets` that matches the
constructor `choice` (same function, or a subtype of the type).
"""
function component(choice, ::Type{C}, what::String, presets::Pair...) where {C}
    choice isa C && return choice
    for (constructor, make) in presets
        matches = choice === constructor ||
                  (choice isa Type && constructor isa Type && choice <: constructor)
        matches && return make()
    end
    available = join(map(p -> string(first(p)), presets), ", ")
    throw(ArgumentError("$what: no preset for `$choice`. Presets: $available, or pass a ready-made $(nameof(C))."))
end

"""Damage component: a constructor, an instance, or a tuple (tensile, shear) of them (CombinedDamage)."""
damage_component(choice::Tuple, what::String, presets::Pair...) =
    CombinedDamage(map(c -> component(c, AbstractDamage, what, presets...), choice)...)
damage_component(choice, what::String, presets::Pair...) = component(choice, AbstractDamage, what, presets...)
