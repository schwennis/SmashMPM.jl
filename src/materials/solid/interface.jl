# ---------------------------------------------------------------------------- #
#               Component interfaces of the modular SolidMaterial              #
# ---------------------------------------------------------------------------- #
# Every slot of SolidMaterial is an abstract type with a small set of functions.
# Rules that keep the coupling flat:
#
#   1. Plasticity and damage get (component, own_state, …, ctx::ConstitutiveContext)
#      and return their OWN new state. They never see another component.
#   2. Everything they need from the others is a field of `ctx` (p, K, α, D, εp, c …).
#   3. The pipeline fills `ctx` through the STATE ACCESSORS below. A new state type
#      only implements the accessor of its own quantity
#      (e.g. `damage_variable(::MyDamageState)`); NullState returns the neutral value.
#      There is deliberately NO catch-all accessor: a forgotten method is a
#      MethodError, not a silently undamaged material.
#   4. Inelastic volume changes (porosity, dilatancy, bulking) couple to the EoS only
#      through `volumetric_coupling` (see below).
#   5. Every function has a fallback for the null component, so an unused slot
#      costs nothing (constant folded).
#
# EoS, porosity, elasticity and viscosity only need the kinematics (and the
# porosity the old pressure); they are called before the context exists.
# ---------------------------------------------------------------------------- #

abstract type AbstractEquationOfState end
abstract type AbstractEoSState end
abstract type AbstractPorosity end
abstract type AbstractElasticity end
abstract type AbstractPlasticity end
abstract type AbstractDamage end
abstract type AbstractArtificialViscosity end

"State of stateless components."
struct NullState end


# ---------------------------------------------------------------------------- #
#                              State initialisation                            #
# ---------------------------------------------------------------------------- #
"""
    init_state(component)

Deterministic initial state of a component (also used for type inference of the
particle arrays: the random/body initialization must return the SAME type).
"""
@inline init_state(component) = _not_implemented(:init_state, component)

"""
    init_state(component, rng, n_p, V)

State of one of the `n_p` particles of a body with volume `V`. Overwrite for
randomly distributed initial states. Default: `init_state(component)`.
"""
init_state(component, rng, n_p, V) = init_state(component)

"""
    init_states(component, rng, n_p, V) -> (component, states)

States of ALL particles of a body at once, for initial states that are coupled
across the body (Grady-Kipp flaws). The returned component replaces the original
one in the particle set (it may carry the sampled data).
"""
init_states(component, rng, n_p, V) =
    (component, [init_state(component, rng, n_p, V) for _ in 1:n_p])


# ---------------------------------------------------------------------------- #
#                 State accessors (filled into the context)                    #
# ---------------------------------------------------------------------------- #
# `false` / `true` act as type neutral 0 / 1.
"Pressure stored in an EoS state (field `p` by default). Pure EoS pressure, not the bulk pressure."
@inline pressure(eos_state::AbstractEoSState) = eos_state.p

"Distension α = ρ_s / ρ ≥ 1 of a porosity state (1 without porosity)."
@inline distension(::NullState) = true

"Equivalent plastic strain of a plasticity state (0 without plasticity)."
@inline equivalent_plastic_strain(::NullState) = false

"Damage variable D ∈ [0, 1] of a damage state (0 without damage)."
@inline damage_variable(::NullState) = false

"""
    strength_damage(dm_state) -> D_s ∈ [0, 1]

Damage that a yield surface containing D sees (`ctx.D`). Default: `damage_variable`.
Models with a delayed stress response (Grady-Kipp, Yan with `lag > 0`) return the
ACTING damage D_act, so the strength follows the same delay as the deviator
degradation and the tensile pressure.
"""
@inline strength_damage(dm_state) = damage_variable(dm_state)


# ---------------------------------------------------------------------------- #
#                       Volumetric coupling with the EoS                       #
# ---------------------------------------------------------------------------- #
"""
    volumetric_coupling(component, state) -> (f_ρ, f_p, Δp)

How an inelastic volume change of a porosity, plasticity or damage component enters
the pressure:

    ρ_e = f_ρ ρ                       density at which the EoS is evaluated
    p   = p_EoS(ρ_e, e) / f_p + Δp     bulk pressure

| model                         | f_ρ   | f_p | Δp              |
|:------------------------------|:------|:----|:----------------|
| none (default)                | 1     | 1   | 0               |
| porosity, distension α        | α     | α   | 0  (Carroll-Holt) |
| dilatancy J_p (Yan et al.)    | J_p   | 1   | 0               |
| bulking pressure (JH2)        | 1     | 1   | ΔP              |

The factors of all components are multiplied, the contributions summed.
Default: `(true, true, false)`, i.e. type neutral (1, 1, 0).
"""
@inline volumetric_coupling(::Union{AbstractPorosity, AbstractPlasticity, AbstractDamage}, _) =
    (true, true, false)


# ---------------------------------------------------------------------------- #
#                               Equation of state                              #
# ---------------------------------------------------------------------------- #
# The EoS is the one of the SOLID (matrix) material. It only knows (ρ, e).
# Porosity, dilatancy and bulking are applied by the pipeline (volumetric_coupling),
# damage by `degrade_pressure`. Thus every EoS works for every combination.
"""
    update_eos(eos, eos_state, ρ, e) -> (eos_state_new, c_bulk)
"""
@inline update_eos(eos::AbstractEquationOfState, eos_state, ρ, e) = _not_implemented(:update_eos, eos)

"""
    update_eos_dpde(eos, eos_state, ρ, e) -> (eos_state_new, c_bulk, ∂p/∂e|_ρ)

Like `update_eos`, plus the derivative used by the implicit (trapezoidal) energy
update. Default: ∂p/∂e = 0 (exact for barotropic EoS like Murnaghan).
"""
@inline function update_eos_dpde(eos::AbstractEquationOfState, eos_state, ρ, e)
    st, c = update_eos(eos, eos_state, ρ, e)
    return st, c, zero(e)
end

"""
    correct_eos_energy(eos, eos_state_ref, ρ, e_new, dpde, Δe) -> eos_state_new

EoS state at `e_new = e_ref + Δe` (ρ unchanged) from the state evaluated at e_ref.
Default: exact re-evaluation. Cheaper overrides: linearization (Tillotson) or
reuse (Murnaghan).
"""
@inline correct_eos_energy(eos::AbstractEquationOfState, st, ρ, e_new, dpde, Δe) =
    first(update_eos(eos, st, ρ, e_new))

"""
    eos_energy(eos, e) -> e_eos

Energy the EoS actually evaluates for the specific energy `e`. The linearized
energy update uses ∂p/∂e only on this argument (p is constant where the EoS clamps e).
Default: e. Tillotson: max(e, 0).
"""
@inline eos_energy(::AbstractEquationOfState, e) = e

"Bulk sound speed of the reference configuration."
@inline reference_soundspeed(eos::AbstractEquationOfState) = _not_implemented(:reference_soundspeed, eos)

"Reference density of the solid (field `ρ0` by default)."
@inline reference_density(eos::AbstractEquationOfState) = eos.ρ0

"""
    thermo(eos, eos_state, e) -> (p, T)

Pressure and temperature of an EoS state. EoS with a temperature overwrite it,
otherwise T = 0.
"""
@inline thermo(::AbstractEquationOfState, eos_state::AbstractEoSState, e) = (p = pressure(eos_state), T = zero(e))


# ---------------------------------------------------------------------------- #
#                                   Porosity                                   #
# ---------------------------------------------------------------------------- #
# Runs BEFORE the EoS: it fixes the distension α_{n+1}; its `volumetric_coupling`
# then evaluates the EoS at ρ_s = α ρ and divides the pressure by α.
"""
    update_porosity(porosity, por_state, kin::Kinematics, J_n, p_n) -> por_state_new

`p_n` is the bulk pressure of t_n (for pressure driven models like P-α).
"""
@inline update_porosity(por::AbstractPorosity, st, kin::Kinematics, J_n, p_n) = _not_implemented(:update_porosity, por)

"Initial distension α0 (sets the default bulk reference density ρ_s0 / α0)."
@inline initial_distension(::AbstractPorosity) = true


# ---------------------------------------------------------------------------- #
#                                  Elasticity                                  #
# ---------------------------------------------------------------------------- #
"""
    elastic_trial(el, el_state, kin::Kinematics) -> (s_tr, el_tr, G)

Trial deviator, trial elastic state and the effective shear modulus G used by the
return map.
"""
@inline elastic_trial(el::AbstractElasticity, el_state, kin::Kinematics) = _not_implemented(:elastic_trial, el)

"""
    consistent_elastic_state(el, el_tr, s, kin::Kinematics) -> el_state

Elastic state that belongs to the corrected deviator s (after plasticity).
"""
@inline consistent_elastic_state(el::AbstractElasticity, el_tr, s, kin::Kinematics) =
    _not_implemented(:consistent_elastic_state, el)

"Shear modulus of the reference configuration."
@inline shear_modulus(el::AbstractElasticity) = _not_implemented(:shear_modulus, el)

"Deviatoric Kirchhoff stress J s of the (undegraded) elastic state (trapezoidal work)."
@inline kirchhoff_deviator(el::AbstractElasticity, el_state, J) = _not_implemented(:kirchhoff_deviator, el)

"Stored (undegraded) elastic shear energy per unit REFERENCE volume."
@inline elastic_energy(el::AbstractElasticity, el_state, J) = _not_implemented(:elastic_energy, el)


# ---------------------------------------------------------------------------- #
#                                  Plasticity                                  #
# ---------------------------------------------------------------------------- #
# Almost all strength models of impact physics only differ in the shear strength
# Y(p, εp, D, θ). They are `AbstractStrength`s of the generic `YieldPlasticity`
# (plasticity/yield_plasticity.jl), which does the return map. A model with a
# genuinely different algorithm (Gurson, cap models) implements `return_map` itself.
"""
    return_map(pl, pl_state, s_tr, G, ctx) -> (s, pl_state_new)

Plastic corrector on the UNdegraded trial deviator `s_tr`.
"""
@inline return_map(pl::AbstractPlasticity, pl_state, s_tr, G, ctx) = _not_implemented(:return_map, pl)

"""
    damage_degrades_deviator(pl) -> Bool

`true` (default): the damage model scales the deviator by `degradation` (Benz &
Asphaug). `false`: the yield surface contains the damage itself (Collins et al.),
the deviator is limited by the yield surface only and NOT degraded a second time.
The tensile pressure is degraded by `degrade_pressure` in both cases.
"""
@inline damage_degrades_deviator(::AbstractPlasticity) = true

"""
    acting_pressure(pl, dm, dm_state, p) -> p_acting

Pressure that acts on the particle (yield surface, energy update, stored stress)
for the raw bulk pressure `p`. Default: `degrade_pressure(dm, dm_state, p)` of the
damage model. A plasticity model whose yield surface contains its own tensile cap
(Collins et al. in miluphcuda) replaces it, so the tension is not degraded twice.
"""
@inline acting_pressure(::AbstractPlasticity, dm::AbstractDamage, dm_state, p) = degrade_pressure(dm, dm_state, p)


# ---------------------------------------------------------------------------- #
#                                    Damage                                    #
# ---------------------------------------------------------------------------- #
"""
    update_damage(dm, dm_state, s, Δεp, ctx) -> dm_state_new

- `s`:   UNDEGRADED deviator of t_{n+1} (after the return map, before `degradation`);
         together with the undegraded `ctx.p` it is the stress of the undamaged
         material, so tensile models get the strain as σ_max / E
- `Δεp`: equivalent plastic strain increment of this step
Tensile models use s and `ctx.p`, strain based models Δεp.
"""
@inline update_damage(dm::AbstractDamage, dm_state, s, Δεp, ctx) = _not_implemented(:update_damage, dm)

"""
    degradation(dm, dm_state) -> g ∈ [0, 1]

Factor of the deviatoric stress (not applied if `damage_degrades_deviator` is false).
"""
@inline degradation(dm::AbstractDamage, dm_state) = _not_implemented(:degradation, dm)

"""
    degrade_pressure(dm, dm_state, p) -> p_damaged

Effect of damage on the pressure, e.g. no tension in fragments. Default: p.
"""
@inline degrade_pressure(::AbstractDamage, dm_state, p) = p

"""
    is_fractured(dm, dm_state) -> Bool

Completely destroyed particle (no shear and tensile strength left): isotropic F,
no artificial viscosity in expansion, dust field of FractureContact. Default: false.
"""
@inline is_fractured(::AbstractDamage, dm_state) = false

"Upper bound of J = det F for fractured particles. Default: 10."
@inline fractured_max_J(::AbstractDamage) = 10

"""
    regularize_deformation(dm, dm_state, F) -> F_reg

For fractured particles F carries no information any more, but
F_{n+1} = (I + C dt) F_n keeps multiplying with the noisy velocity gradient, so for
isolated fragments it grows until it is singular. Therefore it is replaced by the
isotropic tensor with the same (bounded) volume ratio
    F_reg = J^{1/3} I,   J = clamp(det F, eps, J_max).
Intact particles are returned unchanged.
"""
@inline function regularize_deformation(dm::AbstractDamage, dm_state, F::SMatrix{3, 3, T, 9}) where {T}
    is_fractured(dm, dm_state) || return F
    J = clamp(det(F), eps(T), T(fractured_max_J(dm)))   # det F <= 0 only after a CFL violation
    return cbrt(J) * one(SMatrix{3, 3, T, 9})
end


# ---------------------------------------------------------------------------- #
#                             Artificial viscosity                             #
# ---------------------------------------------------------------------------- #
"""
    viscous_pressure(av, kin::Kinematics, c) -> q
"""
@inline viscous_pressure(av::AbstractArtificialViscosity, kin::Kinematics, c) = _not_implemented(:viscous_pressure, av)


# ---------------------------------------------------------------------------- #
#                                  Null models                                 #
# ---------------------------------------------------------------------------- #
"No porosity: α = 1, the EoS sees the bulk density."
struct NoPorosity <: AbstractPorosity end
@inline init_state(::NoPorosity) = NullState()
@inline update_porosity(::NoPorosity, st, kin::Kinematics, J_n, p_n) = st

"No strength limit: the trial deviator is kept."
struct NullPlasticity <: AbstractPlasticity end
@inline init_state(::NullPlasticity) = NullState()
@inline return_map(::NullPlasticity, st, s_tr, G, ctx) = (s_tr, st)

"No damage."
struct NoDamage <: AbstractDamage end
@inline init_state(::NoDamage) = NullState()
@inline update_damage(::NoDamage, st, s, Δεp, ctx) = st
@inline degradation(::NoDamage, st) = true    # type neutral 1

"No artificial viscosity."
struct NoViscosity <: AbstractArtificialViscosity end
@inline viscous_pressure(::NoViscosity, kin::Kinematics, c) = zero(c)