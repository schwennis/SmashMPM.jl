"""
    Basalt(::Type{T}=Float64; eos=TillotsonEOS, elasticity=HypoElasticity, damage=GradyKipp95Damage,
           plasticity=NullPlasticity, porosity=NoPorosity(), viscosity=NoViscosity())

Basalt with selectable components. Every component is either a constructor (the
preset of basalt below) or a ready-made instance (see `component`).

- `eos`: `TillotsonEOS`, `MurnaghanEOS`.
- `elasticity`: `HypoElasticity`, `HyperElasticity` (μ = 23.1 GPa).
- `damage`: `GradyKipp95Damage` (all flaws explicit, Benz & Asphaug 1995), `GradyKipp94Damage`
  (one explicit flaw per particle + implicit flaws, Benz & Asphaug 1994), `YanGradyKippDamage`
  (flaw statistics of Yan et al. 2026), `NoDamage`, and the combinations
  `(GradyKipp95Damage, ShearDamage)` / `(GradyKipp94Damage, ShearDamage)` (for the pressure
  dependent strengths).
- `plasticity` (all shear strengths Y are compared with √J2):
  - `LundborgPlasticity`: modified Lundborg model of Yan et al. (2026), Table 6
    (Y0 = 90 MPa, Ym = 1.5 GPa, μi = 1.5, μd = 0.8, qψ = 0.256, dilatant flow with the
    default bulking cap εv_max = ln 1.25 of `LundborgPlasticity`).
    Laboratory case of Table 4: `LundborgPlasticity(; Y0 = 10e6, Ym = 3.5e9, μi = 1.5, μd = 0.8, qψ = 0.256)`.
  - `CollinsPlasticity`: Collins et al. (2004) as in miluphcuda, parameters of its example
    examples/impact/material.cfg (Y0 = 0.1 MPa, Ym = 1.5 GPa, μi = tan 0.98, μd = tan 0.675,
    Y0d = 0, radial return, no melting).
  - `NullPlasticity`: no strength limit.
- `porosity`: an `AbstractPorosity` instance (default `NoPorosity()`).
- `viscosity`: an `AbstractArtificialViscosity` instance (default `NoViscosity()`).
"""
function Basalt(
    ::Type{T} = Float64;
    eos = TillotsonEOS,
    elasticity = HypoElasticity,
    damage = GradyKipp95Damage,
    plasticity = NullPlasticity,
    porosity::AbstractPorosity = NoPorosity(),
    viscosity::AbstractArtificialViscosity = NoViscosity(),
) where {T<:AbstractFloat}

    ρ_ref = T(2790.0)   # kg/m^3

    eos_inst = component(eos, AbstractEquationOfState, "Basalt eos",
        TillotsonEOS => () -> TillotsonEOS{T}(
            ρ0 = ρ_ref,
            A = T(26.7e9),
            B = T(26.7e9),
            α = T(5.0),
            β = T(5.0),
            E0 = T(487.0e6),
            Eiv = T(4.72e6),
            Ecv = T(18.2e6),
            a = T(0.5),
            b = T(1.5),
            ρiv = T(2000.0),
        ),
        MurnaghanEOS => () -> MurnaghanEOS{T}(ρ_ref, T(26.7e9), T(5.5), T(0.9)))

    μ = T(2.31e10)
    el_inst = component(elasticity, AbstractElasticity, "Basalt elasticity",
        HyperElasticity => () -> HyperElasticity{T}(μ),
        HypoElasticity  => () -> HypoElasticity{T}(μ))

    # same Weibull parameters for all variants, flaws are distributed per part
    damage_inst = damage_component(damage, "Basalt damage",
        GradyKipp95Damage  => () -> GradyKipp95Damage{T}(E = T(53.1e9), m = 8.5, k = 3.0e39),   # Benz & Asphaug 1995
        GradyKipp94Damage  => () -> GradyKipp94Damage{T}(E = T(53.1e9), m = 8.5, k = 3.0e39),   # Benz & Asphaug 1994
        YanGradyKippDamage => () -> YanGradyKippDamage{T}(E = T(53.1e9), m = 8.5, k = 3.0e39),
        ShearDamage        => () -> ShearDamage{T}(),
        NoDamage           => () -> NoDamage())

    pl_inst = component(plasticity, AbstractPlasticity, "Basalt plasticity",
        LundborgPlasticity => () -> LundborgPlasticity(Y0 = T(90e6), Ym = T(1.5e9), μi = T(1.5), μd = T(0.8), qψ = T(0.256)),
        CollinsPlasticity  => () -> CollinsPlasticity(Y0 = T(1e5), Ym = T(1.5e9), μi = T(tan(0.98)), μd = T(tan(0.675))),
        NullPlasticity     => () -> NullPlasticity())

    # bulk reference density: default of SolidMaterial
    return SolidMaterial(; eos = eos_inst, porosity, elasticity = el_inst,
                         plasticity = pl_inst, damage = damage_inst, viscosity)
end
