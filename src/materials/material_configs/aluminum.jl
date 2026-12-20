"""
    Aluminum(::Type{T}=Float64; eos=TillotsonEOS, elasticity=HypoElasticity, damage=NoDamage,
             plasticity=NullPlasticity, viscosity=NoViscosity())

Aluminum. Every component is either a constructor (the preset of aluminum
below) or a ready-made instance (see `component`), e.g.
`plasticity = J2Plasticity(; σ_y0 = 2.76e8, H = 6.8e8)`.

- `eos`: `TillotsonEOS`.
- `elasticity`: `HypoElasticity`, `HyperElasticity` (μ = 26 GPa).
- `damage`: `NoDamage`, `GradyKipp95Damage` (all flaws explicit, Benz & Asphaug 1995),
  `GradyKipp94Damage` (one explicit flaw per particle, Benz & Asphaug 1994).
- `plasticity`: `NullPlasticity` or an instance.
- `viscosity`: an `AbstractArtificialViscosity` instance.
"""
function Aluminum(
    ::Type{T} = Float64;
    eos = TillotsonEOS,
    elasticity = HypoElasticity,
    damage = NoDamage,
    plasticity = NullPlasticity,
    viscosity::AbstractArtificialViscosity = NoViscosity(),
) where {T<:AbstractFloat}

    ρ_ref = T(2700.0)   # kg/m^3

    eos_inst = component(eos, AbstractEquationOfState, "Aluminum eos",
        TillotsonEOS => () -> TillotsonEOS{T}(
            ρ0 = ρ_ref,
            A = T(75.2e9),
            B = T(65.0e9),
            α = T(5.0),
            β = T(5.0),
            E0 = T(5e6),
            Eiv = T(3e6),
            Ecv = T(13.9e6),
            a = T(0.5),
            b = T(1.63),
            ρiv = zero(T)
        ))

    μ = T(26e9)
    el_inst = component(elasticity, AbstractElasticity, "Aluminum elasticity",
        HyperElasticity => () -> HyperElasticity{T}(μ),
        HypoElasticity  => () -> HypoElasticity{T}(μ))

    # σ_t = 310 MPa at V_ref = 1 cm^3
    damage_inst = damage_component(damage, "Aluminum damage",
        GradyKipp95Damage => () -> GradyKipp95Damage{T}(E = T(69.0e9), m = 9.0, k = 1.3e27),
        GradyKipp94Damage => () -> GradyKipp94Damage{T}(E = T(69.0e9), m = 9.0, k = 1.3e27),
        NoDamage          => () -> NoDamage())

    pl_inst = component(plasticity, AbstractPlasticity, "Aluminum plasticity",
        NullPlasticity => () -> NullPlasticity())

    return SolidMaterial(; eos = eos_inst, elasticity = el_inst,
                         plasticity = pl_inst, damage = damage_inst, viscosity, ρ = ρ_ref)
end
