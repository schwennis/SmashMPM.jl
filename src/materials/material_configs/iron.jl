"""
    Iron(::Type{T}=Float64; eos=TillotsonEOS, elasticity=HypoElasticity, damage=NoDamage,
         plasticity=NullPlasticity, viscosity=NoViscosity())

Iron. Every component is either a constructor (the preset of iron below) or a
ready-made instance (see `component`), e.g. `plasticity = J2Plasticity(; σ_y0 = 2.5e8, H = 1.0e9)`.

- `eos`: `TillotsonEOS`, `MurnaghanEOS`.
- `elasticity`: `HypoElasticity`, `HyperElasticity` (μ = 105 GPa).
- `damage`: `NoDamage`, `GradyKipp95Damage` (all flaws explicit, Benz & Asphaug 1995),
  `GradyKipp94Damage` (one explicit flaw per particle, Benz & Asphaug 1994).
- `plasticity`: `NullPlasticity` or an instance.
- `viscosity`: an `AbstractArtificialViscosity` instance.
"""
function Iron(
    ::Type{T} = Float64;
    eos = TillotsonEOS,
    elasticity = HypoElasticity,
    damage = NoDamage,
    plasticity = NullPlasticity,
    viscosity::AbstractArtificialViscosity = NoViscosity(),
) where {T<:AbstractFloat}

    ρ_ref = T(7874.0)   # kg/m^3

    eos_inst = component(eos, AbstractEquationOfState, "Iron eos",
        TillotsonEOS => () -> TillotsonEOS{T}(
            ρ0 = ρ_ref,
            A = T(128.0e9),
            B = T(105.0e9),
            α = T(5.0),
            β = T(5.0),
            E0 = T(9.5e6),
            Eiv = T(2.4e6),
            Ecv = T(8.67e6),
            a = T(0.5),
            b = T(0.15),
            ρiv = zero(T)
        ),
        MurnaghanEOS => () -> MurnaghanEOS{T}(ρ_ref, T(113.5e9), T(5.32), T(0.9)))

    μ = T(105e9)
    el_inst = component(elasticity, AbstractElasticity, "Iron elasticity",
        HyperElasticity => () -> HyperElasticity{T}(μ),
        HypoElasticity  => () -> HypoElasticity{T}(μ))

    # σ_t = 350 MPa at V_ref = 1 cm^3
    damage_inst = damage_component(damage, "Iron damage",
        GradyKipp95Damage => () -> GradyKipp95Damage{T}(E = T(211.0e9), m = 9.0, k = 1.0e31),
        GradyKipp94Damage => () -> GradyKipp94Damage{T}(E = T(211.0e9), m = 9.0, k = 1.0e31),
        NoDamage          => () -> NoDamage())

    pl_inst = component(plasticity, AbstractPlasticity, "Iron plasticity",
        NullPlasticity => () -> NullPlasticity())

    return SolidMaterial(; eos = eos_inst, elasticity = el_inst,
                         plasticity = pl_inst, damage = damage_inst, viscosity, ρ = ρ_ref)
end
