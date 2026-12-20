"""
    Nylon(::Type{T}=Float64; eos=TillotsonEOS, elasticity=HypoElasticity, damage=NoDamage,
          plasticity=J2Plasticity, viscosity=NoViscosity())

Nylon projectile as in Benz and Asphaug (1994) and Yan et al. (2026), Table 1.
Every component is either a constructor (the preset of nylon below) or a
ready-made instance (see `component`).

- `eos`: `TillotsonEOS`.
- `elasticity`: `HypoElasticity`, `HyperElasticity` (E = 219 MPa, ν = 0.45).
- `damage`: `NoDamage` or an instance.
- `plasticity`: `J2Plasticity` (σ_y0 = 10 MPa, H = 2.19 MPa), `NullPlasticity`, or an instance.
- `viscosity`: an `AbstractArtificialViscosity` instance.
"""
function Nylon(
    ::Type{T} = Float64;
    eos = TillotsonEOS,
    elasticity = HypoElasticity,
    damage = NoDamage,
    plasticity = J2Plasticity,
    viscosity::AbstractArtificialViscosity = NoViscosity(),
) where {T<:AbstractFloat}

    ρ_ref = T(1180.0)   # kg/m^3

    eos_inst = component(eos, AbstractEquationOfState, "Nylon eos",
        TillotsonEOS => () -> TillotsonEOS{T}(
            ρ0 = ρ_ref,
            A = T(10.1e9),     # A   (Pa)
            B = T(33.8e9),     # B   (Pa)
            α = T(10.0),       # α
            β = T(5.0),        # β
            E0 = T(7.0e6),     # E0  (J/kg)
            Eiv = T(2.0e6),    # Eiv (J/kg)
            Ecv = T(2.4e6),    # Ecv (J/kg)
            a = T(0.6),        # a
            b = T(2.0),        # b
            ρiv = T(1100.0),   # ρiv (kg/m^3)
        ))

    μ = T(219e6 / (2 * (1 + 0.45)))   # E = 219 MPa, ν = 0.45
    el_inst = component(elasticity, AbstractElasticity, "Nylon elasticity",
        HyperElasticity => () -> HyperElasticity{T}(μ),
        HypoElasticity  => () -> HypoElasticity{T}(μ))

    damage_inst = damage_component(damage, "Nylon damage", NoDamage => () -> NoDamage())

    pl_inst = component(plasticity, AbstractPlasticity, "Nylon plasticity",
        J2Plasticity   => () -> J2Plasticity(σ_y0 = T(10e6), H = T(2.19e6)),
        NullPlasticity => () -> NullPlasticity())

    return SolidMaterial(; eos = eos_inst, elasticity = el_inst,
                         plasticity = pl_inst, damage = damage_inst, viscosity, ρ = ρ_ref)
end
