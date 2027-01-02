# ---------------------------------------------------------------------------- #
#                            Modular Solid Material                            #
# ---------------------------------------------------------------------------- #
#
# A SolidMaterial is a fixed sequence of exchangeable components (slots):
#
#   slot          abstract type                   examples
#   eos           AbstractEquationOfState         TillotsonEOS, MurnaghanEOS
#   porosity      AbstractPorosity                NoPorosity
#   elasticity    AbstractElasticity              HypoElasticity, HyperElasticity
#   plasticity    AbstractPlasticity              NullPlasticity, YieldPlasticity
#                                                 (J2Plasticity, CollinsPlasticity, LundborgPlasticity)
#   damage        AbstractDamage                  NoDamage, GradyKipp94Damage, GradyKipp95Damage,
#                                                 YanGradyKippDamage, ShearDamage, CombinedDamage
#   viscosity     AbstractArtificialViscosity     NoViscosity, BulkViscosity
#
# Coupling ("hub" instead of pairwise interfaces):
#   The components never call each other. Before plasticity and damage run, the
#   pipeline collects everything that is shared (p, K, α, D, εp, c, J, ρ, …) into one
#   immutable `ConstitutiveContext` (solid/constitutive_context.jl). Volume changes
#   of porosity, dilatancy or bulking reach the EoS through `volumetric_coupling`
#   (solid/interface.jl). Adding a model therefore never requires changes in the
#   other models or in this file.
#
# One step t_n -> t_{n+1} (material_model):
#   1. Kinematics      F_r = regularize_deformation(damage, F) (fractured: J^{1/3} I), J, J_n, ρ
#   2. Porosity        α = update_porosity(porosity, …)
#   3. Thermodynamics  (f_ρ, f_p, Δp) = coupling(porosity_{n+1}, plasticity_n, damage_n)
#                      p_s, c_b, ∂p_s/∂e = EoS(f_ρ ρ, e_n),   p = p_s / f_p + Δp
#                      -> ctx = ConstitutiveContext(kin, J, J_n, ρ0, ρ, ρ_e, α, e_n, p, K, θ, c_n, c_0, D_n, εp_n)
#                         (D_n = strength_damage: the ACTING damage of models with a delay)
#   4. Elastic trial   s_tr, el_tr, G = elastic_trial(elasticity, el_n, kin)
#   5. Plasticity      s, pl = return_map(plasticity, pl_n, s_tr, G, ctx)   (ctx.p: acting pressure)
#                      el    = consistent_elastic_state(elasticity, el_tr, s, kin)
#   5b. Fractured      s = 0, el = init_state if damage degrades the deviator
#                      (released energy -> heat in step 9a)
#   6. Recoupling      plastic volume change (dilatancy) changed (f_ρ, f_p, Δp): EoS again
#   7. Damage          dm = update_damage(damage, dm_n, s, Δεp, ctx),   s = g s   (s, ctx.p undegraded)
#                      (g = 1 if the yield surface already contains D)
#   8. Viscosity       q = viscous_pressure(viscosity, kin, c_n)   (0 in expanded fragments)
#   9. Energy          heat = [½(τ_n + τ_{n+1}) : D dt - ΔW_el] / ρ0
#                      e    = e_n + heat - ½(p_n + p_{n+1} + q_n + q_{n+1})(det F - J_n) / ρ0   (trapezoidal, implicit in p)
#  10. EoS correction  p_{n+1} = acting_pressure(plasticity, damage, (p_s + ∂p_s/∂e Δe) / f_p + Δp_{n+1})
#                      (default: degrade_pressure of the damage model; Collins: tensile cap)
#                      (fractured: no tension, p_{n+1} >= 0)
#  11. Assembly        σ = s - (p + q) I,   c = √(c_b² + g 4G / (3ρ)),
#                      c_b = max(c_b(e_n), c_b(e_{n+1})), expanded: c_b >= c_0
#
# Steps 9-11 are generic: they only use the interface functions, so they are
# correct for every combination of components.
# ---------------------------------------------------------------------------- #

include("solid/constitutive_context.jl")
include("solid/interface.jl")


# ---------------------------------------------------------------------------- #
#                                Composite types                               #
# ---------------------------------------------------------------------------- #
struct SolidMaterial{T,
                     EoS <: AbstractEquationOfState,
                     PO  <: AbstractPorosity,
                     EL  <: AbstractElasticity,
                     PL  <: AbstractPlasticity,
                     DM  <: AbstractDamage,
                     AV  <: AbstractArtificialViscosity} <: AbstractMaterial
    eos::EoS
    porosity::PO
    elasticity::EL
    plasticity::PL
    damage::DM
    viscosity::AV
    ρ::T            # bulk reference density (= ρ_s0 / α0 for porous material)
end

"""
    SolidMaterial(; eos, elasticity, porosity = NoPorosity(), plasticity = NullPlasticity(),
                  damage = NoDamage(), viscosity = NoViscosity(),
                  ρ = reference_density(eos) / initial_distension(porosity))

Modular solid. `ρ` is the BULK reference density; by default it follows from the
solid density of the EoS and the initial distension, so that the undeformed porous
body is stress free.
"""
function SolidMaterial(; eos, elasticity, porosity = NoPorosity(), plasticity = NullPlasticity(),
                       damage = NoDamage(), viscosity = NoViscosity(), ρ = nothing)
    ρ_s = reference_density(eos)
    ρ_b = isnothing(ρ) ? oftype(ρ_s, ρ_s / initial_distension(porosity)) : ρ   # precision of the EoS
    return SolidMaterial(eos, porosity, elasticity, plasticity, damage, viscosity, ρ_b)
end

# Components may hold arrays (Grady-Kipp flaws) that have to move to the device
Adapt.@adapt_structure SolidMaterial

Base.@kwdef struct SolidMaterialState{T, EoSState <: AbstractEoSState, POState, ELState, PLState, DMState} <: AbstractMaterialState
    c::T                                # longitudinal wave speed
    e::T                                # specific internal energy
    eos_state::EoSState                 # state of the SOLID EoS (pure EoS pressure, not the bulk pressure)
    porosity_state::POState = NullState()
    elastic_state::ELState
    plastic_state::PLState
    damage_state::DMState
    q::T = zero(c)                      # artificial viscosity that acted in the last kick (energy update)
end

"""
    remake_state(st::SolidMaterialState; c, e, eos_state, porosity_state, elastic_state,
                 plastic_state, damage_state, q)

Copy of `st` with the given fields replaced.
"""
@inline remake_state(st::SolidMaterialState; c = st.c, e = st.e, eos_state = st.eos_state,
                     porosity_state = st.porosity_state, elastic_state = st.elastic_state,
                     plastic_state = st.plastic_state, damage_state = st.damage_state, q = st.q) =
    SolidMaterialState(c, e, eos_state, porosity_state, elastic_state, plastic_state, damage_state, q)


# ---------------------------------------------------------------------------- #
#                                Initialisation                                #
# ---------------------------------------------------------------------------- #
"Wave speed of the reference state √(c_b² + 4 G0 / (3 ρ))."
@inline reference_wavespeed(mat::SolidMaterial) =
    sqrt(reference_soundspeed(mat.eos)^2 + 4shear_modulus(mat.elasticity) / (3mat.ρ))

@inline function initial_material_state(mat::SolidMaterial{T}) where {T}
    return SolidMaterialState(T(reference_wavespeed(mat)), zero(T),
                              init_state(mat.eos), init_state(mat.porosity), init_state(mat.elasticity),
                              init_state(mat.plasticity), init_state(mat.damage), zero(T))
end

function initial_material_state(mat::SolidMaterial{T}, rng, n_p, V) where {T}
    return SolidMaterialState(T(reference_wavespeed(mat)), zero(T),
                              init_state(mat.eos, rng, n_p, V), init_state(mat.porosity, rng, n_p, V),
                              init_state(mat.elasticity, rng, n_p, V), init_state(mat.plasticity, rng, n_p, V),
                              init_state(mat.damage, rng, n_p, V), zero(T))
end

# All particles of a body at once. Every stateful slot may couple its initial states
# across the body (Grady-Kipp flaws) and return a new component instance.
function initial_material_states(mat::SolidMaterial{T}, rng, n_p, V) where {T}
    eos, eos_st = init_states(mat.eos, rng, n_p, V)
    por, por_st = init_states(mat.porosity, rng, n_p, V)
    el,  el_st  = init_states(mat.elasticity, rng, n_p, V)
    pl,  pl_st  = init_states(mat.plasticity, rng, n_p, V)
    dm,  dm_st  = init_states(mat.damage, rng, n_p, V)
    mat_body = SolidMaterial(eos, por, el, pl, dm, mat.viscosity, mat.ρ)
    c0       = T(reference_wavespeed(mat))
    states   = [SolidMaterialState(c0, zero(T), eos_st[i], por_st[i], el_st[i], pl_st[i], dm_st[i], zero(T))
                for i in 1:n_p]
    return mat_body, states
end


# ---------------------------------------------------------------------------- #
#                 Material interface (solver, transfer, export)                #
# ---------------------------------------------------------------------------- #
@inline soundspeed(::SolidMaterial, st::SolidMaterialState) = st.c

# Heat of the transfer goes into e BEFORE the material update, so the EoS of this
# step already sees it (p(ρ_{n+1}, e_n + Δe)).
has_internal_energy(::SolidMaterial) = true
@inline internal_energy(::SolidMaterial, st::SolidMaterialState) = st.e
@inline add_heat(::SolidMaterial, st::SolidMaterialState, Δe) = remake_state(st; e = st.e + Δe)

"""
    deviator_degradation(mat, dm_state) -> g

Factor of the deviatoric stress: g(D) of the damage model, or 1 if the yield
surface of the plasticity model already contains the damage.
"""
@inline function deviator_degradation(mat::SolidMaterial, dm_state)
    g = degradation(mat.damage, dm_state)
    return damage_degrades_deviator(mat.plasticity) ? g : one(g)
end

# Stored (degraded) elastic shear energy; the volumetric part is contained in e
@inline strain_energy(mat::SolidMaterial, st::SolidMaterialState, F) =
    deviator_degradation(mat, st.damage_state) * elastic_energy(mat.elasticity, st.elastic_state, det(F))

# Same regularization as in material_model (state of t_n), used for the stored F
@inline regularize_deformation(mat::SolidMaterial, st::SolidMaterialState, F) =
    regularize_deformation(mat.damage, st.damage_state, F)

"""
    coupling(mat, por_state, pl_state, dm_state, T) -> (f_ρ, f_p, Δp)

Combined `volumetric_coupling` of porosity, plasticity and damage in precision `T`:
product of the factors, sum of the pressure contributions.
"""
@inline function coupling(mat::SolidMaterial, por_st, pl_st, dm_st, ::Type{T}) where {T}
    fρ_a, fp_a, Δp_a = volumetric_coupling(mat.porosity, por_st)
    fρ_b, fp_b, Δp_b = volumetric_coupling(mat.plasticity, pl_st)
    fρ_c, fp_c, Δp_c = volumetric_coupling(mat.damage, dm_st)
    return (T(fρ_a) * T(fρ_b) * T(fρ_c), T(fp_a) * T(fp_b) * T(fp_c), T(Δp_a) + T(Δp_b) + T(Δp_c))
end

"""
    acting_pressure(mat, dm_state, p) -> p_acting

Pressure that acts for the raw bulk pressure `p`: the tensile degradation of the
damage model, or the tensile cap of the plasticity model if it has one (Collins).
"""
@inline acting_pressure(mat::SolidMaterial, dm_state, p) = acting_pressure(mat.plasticity, mat.damage, dm_state, p)

"Bulk pressure of a stored state (EoS pressure with the volumetric coupling), degraded by the damage."
@inline function bulk_pressure(mat::SolidMaterial{T}, st::SolidMaterialState) where {T}
    _, f_p, Δp = coupling(mat, st.porosity_state, st.plastic_state, st.damage_state, T)
    return acting_pressure(mat, st.damage_state, T(pressure(st.eos_state)) / f_p + Δp)
end

# Elastic expansion of the matrix: the EoS sound speed is unreliable there (cold
# expanded Tillotson branch, Murnaghan cutoff) -> reference sound speed.
@inline elastically_expanded(mat::SolidMaterial, ρ_e::T) where {T} = ρ_e < T(reference_density(mat.eos))

# NaN/Inf of a sound speed -> 0, so that `max` with other estimates stays usable
@inline _finite_or_zero(x::T) where {T} = isfinite(x) ? x : zero(T)

"""
    coupled_eos(mat, st, ρ, (f_ρ, f_p, Δp)) -> NamedTuple

EoS at the NEW density with the OLD energy, with the volumetric coupling:
ρ_e = f_ρ ρ, p = p_s(ρ_e, e_n) / f_p + Δp, and the bulk modulus K = ∂p/∂ln ρ_e.
"""
@inline function coupled_eos(mat::SolidMaterial, st::SolidMaterialState, ρ::T, (f_ρ, f_p, Δp)) where {T}
    ρ_e = f_ρ * ρ
    eos_0, c_b, dpde_s = update_eos_dpde(mat.eos, st.eos_state, ρ_e, st.e)
    th  = thermo(mat.eos, eos_0, st.e)
    c_K = elastically_expanded(mat, ρ_e) ? T(reference_soundspeed(mat.eos)) : T(c_b)
    K   = ρ_e * c_K^2 / f_p
    K   = isfinite(K) ? max(K, zero(T)) : zero(T)
    return (; eos_0, c_b = T(c_b), dpde_s = T(dpde_s), ρ_e, p = T(th.p) / f_p + Δp, K,
            temperature = T(th.T), f_ρ, f_p, Δp)
end


# ---------------------------------------------------------------------------- #
#                         Material model (the pipeline)                        #
# ---------------------------------------------------------------------------- #
@inline function material_model(mat::SolidMaterial, st::SolidMaterialState, F::SMatrix{3, 3, T, 9},
                                C::SMatrix{3, 3, T, 9}, V0::T, m::T, dt::T, dx::T) where {T}
    I3 = one(SMatrix{3, 3, T, 9})

    # 1. Kinematics
    # F = (I + C dt) F_n is the unregularized trial F, so J_n = det(F_n) is exact here.
    # Fractured particles (state of t_n) get F = J^{1/3} I with bounded J; the G2P2G
    # kernel stores the same regularized F.
    det_Δf = det(I3 + dt * C)
    J_n    = det_Δf > zero(T) ? det(F) / det_Δf : det(F)
    F_r    = regularize_deformation(mat.damage, st.damage_state, F)
    kin    = Kinematics(F_r, C, V0, m, dt, dx)
    J      = det(F_r)
    ρ0     = m / V0                                  # bulk reference density of the particle
    ρ      = ρ0 / J
    D      = strain_rate(kin)

    # 2. Porosity: distension of t_{n+1} from the kinematics and the old bulk pressure
    _, f_p_n, Δp_n = coupling(mat, st.porosity_state, st.plastic_state, st.damage_state, T)
    p_n_raw = T(pressure(st.eos_state)) / f_p_n + Δp_n                 # bulk pressure of t_n, undamaged
    por_st  = update_porosity(mat.porosity, st.porosity_state, kin, J_n, p_n_raw)

    # 3. Thermodynamics at the NEW density with the old energy (time-consistent pressure
    #    for strength and damage, start of the linearized energy update)
    th  = coupled_eos(mat, st, ρ, coupling(mat, por_st, st.plastic_state, st.damage_state, T))
    ctx = ConstitutiveContext{T}(kin, J, J_n, ρ0, ρ, th.ρ_e, T(distension(por_st)), st.e, th.p, th.K,
                                 th.temperature, st.c, T(reference_wavespeed(mat)),
                                 T(strength_damage(st.damage_state)),
                                 T(equivalent_plastic_strain(st.plastic_state)))

    # 4. Elastic predictor
    s_tr, el_tr, G = elastic_trial(mat.elasticity, st.elastic_state, kin)

    # 5. Plastic corrector (on the undegraded deviator). The yield surface sees the
    #    pressure that ACTS (tension degraded with D_act of t_n, 0 when fractured, or
    #    the tensile cap of Collins, see `acting_pressure`): a
    #    partially broken particle under tension would otherwise be evaluated with the full
    #    Tillotson tension and Y_i(p) of Lundborg/Collins would vanish too early. The
    #    pressure range of the dilatancy follows the same pressure. Damage and EoS keep
    #    the undegraded ctx.p.
    ctx_pl = with_thermo(ctx, ctx.ρ_e, T(acting_pressure(mat, st.damage_state, ctx.p)),
                         ctx.K, ctx.temperature)
    s, pl_st = return_map(mat.plasticity, st.plastic_state, s_tr, G, ctx_pl)
    el_st    = consistent_elastic_state(mat.elasticity, el_tr, s, kin)
    Δεp      = T(equivalent_plastic_strain(pl_st)) - ctx.εp

    # 5b. Fractured particles (damage of t_n) carry no shear. Without the reset the
    #     undegraded elastic state (hypo: s, hyper: b̄ₑ) keeps growing with the noisy
    #     velocity gradient: g s with g <= 1 - D_frac becomes a real stress, and for
    #     hyperelasticity G = μ tr(b̄ₑ) / 3J and with it c explode (tiny time step).
    #     The stored energy g_n W_n is released into heat by step 9a automatically
    #     (τ_{n+1} = 0, W_{n+1} = 0).
    #     Only if the damage model degrades the deviator: a yield surface that contains D
    #     (Collins, Lundborg) bounds s itself, and the rubble keeps its friction Y_d(p).
    if damage_degrades_deviator(mat.plasticity) && is_fractured(mat.damage, st.damage_state)
        s     = zero(s)
        el_st = init_state(mat.elasticity)
        G     = min(G, oftype(G, shear_modulus(mat.elasticity)))   # stiffness of the reset state
    end

    # 6. Recoupling: the plastic state changed the volume of the matrix (dilatancy J_p)
    #    -> EoS at the new elastic density. Linearized this is p* + K qψ Δλ, the pressure
    #    correction of the return map. Skipped (no second EoS call) without volume change.
    vc = coupling(mat, por_st, pl_st, st.damage_state, T)
    if vc != (th.f_ρ, th.f_p, th.Δp)
        th  = coupled_eos(mat, st, ρ, vc)
        ctx = with_thermo(ctx, th.ρ_e, th.p, th.K, th.temperature)
    end

    # 7. Damage. It sees the undamaged stress (s and ctx.p undegraded) and converts it
    #    to a strain with the undamaged modulus; g = 1 if the yield surface contains the
    #    damage (Collins, Lundborg-Yan).
    g_n   = T(deviator_degradation(mat, st.damage_state))
    dm_st = update_damage(mat.damage, st.damage_state, s, Δεp, ctx)
    g     = T(deviator_degradation(mat, dm_st))
    s     = g * s

    # 8. Viscosity
    # In fractured, expanded material the (rate based, lagging) q only does negative
    # work during recompaction of the fragments and drives e below zero -> switched off.
    fractured_expanded = is_fractured(mat.damage, dm_st) && J > one(T)
    q = fractured_expanded ? zero(T) : T(viscous_pressure(mat.viscosity, kin, st.c))

    # 9. Energy update (generic)
    # 9a. Heat of the deviatoric work (plasticity + damage):
    #     heat = ½(τ_n + τ_{n+1}) : Δε - ΔW_el,   Δε = D dt,   τ = J s (degraded)
    #     Trapezoidal work minus the change of the stored energy is consistent to second
    #     order (W_trial - W_{n+1} would only be first order and creates energy).
    τ_n   = g_n * kirchhoff_deviator(mat.elasticity, st.elastic_state, J_n)
    τ_np1 = J * s
    W_n   = g_n * elastic_energy(mat.elasticity, st.elastic_state, J_n)
    W_np1 = g   * elastic_energy(mat.elasticity, el_st, J)
    heat  = (T(0.5) * dt * dot(τ_n + τ_np1, D) - (W_np1 - W_n)) / ρ0

    # 9b. Volume work, trapezoidal in p:  Δv = (det F - J_n) / ρ0   (det F: trial F, not limited to J_max)
    #     e = e_n + heat - ½(p_n + p_{n+1} + q_n + q_{n+1}) Δv,   p_{n+1} = p_s(ρ_e, e) / f_p + Δp_{n+1}
    #     q trapezoidal as well: a stress acts in the kick between two velocities, so half of
    #     its work belongs to the strain increment before the kick (this step) and half to the
    #     one after it (next step). With q_{n+1} alone the heat of a shock is too large by
    #     O(dt), because the kick itself already slows down the compression.
    #     Predictor with p_n, then one linearized correction p(e) ≈ p* + k (e - e*):
    #     e = e* - ½ (p* - p_n) Δv / (1 + ½ k Δv)
    #     p is the bulk pressure, so the crush work of the pores (p Δv while α drops) and
    #     the work of dilatancy end up in e automatically.
    #     Δp_{n+1} includes the new damage state (bulking); f_ρ, f_p use the damage of t_n.
    _, _, Δp_np1 = coupling(mat, por_st, pl_st, dm_st, T)
    dpde   = th.dpde_s / th.f_p                                         # ∂p/∂e of the bulk pressure
    Δv     = (det(F) - J_n) / ρ0
    p_n    = T(acting_pressure(mat, st.damage_state, p_n_raw))  # pressure that acted at t_n
    e_pred = st.e + heat - (p_n + T(0.5) * (st.q + q)) * Δv

    p_raw  = T(pressure(th.eos_0)) / th.f_p + Δp_np1 + dpde * (e_pred - st.e)   # p(ρ_e, e*) linearized in e
    p_pred = T(acting_pressure(mat, dm_st, p_raw))
    k      = iszero(p_raw) ? dpde : dpde * (p_pred / p_raw)            # degradation also scales ∂p/∂e

    # Safeguard: the denominator approaches 0 only for extreme compression per step
    denom  = one(T) + T(0.5) * k * Δv
    denom  = isfinite(denom) ? max(denom, T(0.5)) : one(T)
    e      = e_pred - T(0.5) * (p_pred - p_n) * Δv / denom

    # 10. EoS at the corrected energy: p_s(ρ_e, e_n) + ∂p_s/∂e (e - e_n) is exactly the pressure
    #     the implicit energy equation was solved with, so e and the stored p stay consistent.
    #     The EoS state keeps the pure EoS pressure; f_p and Δp are reapplied from the states.
    eos_st = correct_eos_energy(mat.eos, th.eos_0, th.ρ_e, e, th.dpde_s, e - st.e)
    p      = T(acting_pressure(mat, dm_st, T(pressure(eos_st)) / th.f_p + Δp_np1))

    # 11. Sound speed and assembly of σ. For porous material c_b is the sound speed of
    #     the matrix: an upper bound during compaction (safe for the CFL condition).
    #     c_b is the maximum of the EoS at the old AND the new energy: a particle that
    #     is compressed and heated strongly within one step has p ≫ ρ c_b(e_n)², and a
    #     time step from c_b(e_n) lets it expand several times over in the next step
    #     (e → -1000 MJ/kg, |v| > 20 km/s). Barotropic EoS (∂p/∂e = 0) skip the second call.
    #     In expansion c_0 is only a lower bound (cold expanded Tillotson branch is
    #     unreliable), hot expanded gas keeps its larger c_b.
    c_b = _finite_or_zero(th.c_b)
    if !iszero(th.dpde_s)
        _, c_b_np1 = update_eos(mat.eos, th.eos_0, th.ρ_e, e)
        c_b = max(c_b, _finite_or_zero(T(c_b_np1)))
    end
    if elastically_expanded(mat, th.ρ_e)
        c_b = max(c_b, T(reference_soundspeed(mat.eos)))
    end
    c   = sqrt(c_b^2 + g * 4G / (3ρ))
    σ   = s - (p + q) * I3

    return σ, SolidMaterialState(c, e, eos_st, por_st, el_st, pl_st, dm_st, q)
end


# ---------------------------------------------------------------------------- #
#                             Model implementations                            #
# ---------------------------------------------------------------------------- #
include("eos/murnaghan_eos.jl")
include("eos/tillotson_eos.jl")
include("eos/polytropic_eos.jl")


include("elasticity/hyperelasticity.jl")
include("elasticity/hypoelasticity.jl")

include("viscosity/bulk_viscosity.jl")

include("plasticity/yield_plasticity.jl")
include("plasticity/j2_plasticity.jl")
include("plasticity/collins_plasticity.jl")
include("plasticity/lundborg_plasticity.jl")

include("damage/tensile_damage_helpers.jl")
include("damage/grady_kipp94_damage.jl")
include("damage/grady_kipp95_damage.jl")
include("damage/yan_grady_kipp_damage.jl")
include("damage/shear_damage.jl")
include("damage/combined_damage.jl")