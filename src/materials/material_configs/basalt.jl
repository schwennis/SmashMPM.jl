"""
    Basalt(::Type{T}=Float64; eos=:tillotson, elasticity=:hypoelastic, damage=:grady_kipp,
           plasticity=:none, porosity=NoPorosity(), viscosity=NoViscosity())

Basalt with selectable components. `damage`,
`plasticity` and `porosity` also accept ready-made instances.
Symbols can be passed to use provided values instead.

- `damage`: `:grady_kipp` (explicit flaws, Benz & Asphaug), `:yan_grady_kipp` (flaw
  statistics of Yan et al. 2026), `:grady_kipp_shear` (Grady-Kipp + ShearDamage, for the
  pressure dependent strengths), `:no_damage`.
- `plasticity` (all shear strengths Y are compared with √J2):
  - `:lundborg`: modified Lundborg model of Yan et al. (2026), Table 6
    (Y0 = 90 MPa, Ym = 1.5 GPa, μi = 1.5, μd = 0.8, qψ = 0.256, dilatant flow with the
    default bulking cap εv_max = ln 1.25 of `LundborgPlasticity`).
    Laboratory case of Table 4: `LundborgPlasticity(; Y0 = 10e6, Ym = 3.5e9, μi = 1.5, μd = 0.8, qψ = 0.256)`.
  - `:collins`: Collins et al. (2004) as in miluphcuda, parameters of its example
    examples/impact/material.cfg (Y0 = 0.1 MPa, Ym = 1.5 GPa, μi = tan 0.98, μd = tan 0.675,
    Y0d = 0, radial return, no melting).
  - `:none`: no strength limit.
- `porosity`: e.g. `EpsilonAlphaPorosity(α0 = 1.25)`; the bulk reference density is then
  ρ_s / α0 (stress free porous body).
"""
function Basalt(
    ::Type{T} = Float64;
    eos::Symbol = :tillotson,
    elasticity::Symbol = :hypoelastic,
    damage::Union{Symbol, AbstractDamage} = :grady_kipp,
    plasticity::Union{Symbol, AbstractPlasticity} = :none,
    porosity::AbstractPorosity = NoPorosity(),
    viscosity::AbstractArtificialViscosity = NoViscosity(),
) where {T<:AbstractFloat}

    ρ_ref = T(2790.0)   # kg/m^3

# ---------------------------------------------------------------------------- #
#                               Equation of State                              #
# ---------------------------------------------------------------------------- #
    eos_inst = if eos === :tillotson
        TillotsonEOS{T}(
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
        )
    elseif eos === :murnaghan
        MurnaghanEOS{T}(ρ_ref, T(26.7e9), T(5.5), T(0.9))
    else
        error("Unknown EoS for basalt: :$eos")
    end

# ---------------------------------------------------------------------------- #
#                                  Elasticity                                  #
# ---------------------------------------------------------------------------- #
    μ = T(2.31e10)
    el_inst = if elasticity === :hyperelastic
        HyperElasticity{T}(μ)
    elseif elasticity === :hypoelastic
        HypoElasticity{T}(μ)
    else
        error("Unknown elasticity model for basalt: :$elasticity")
    end

# ---------------------------------------------------------------------------- #
#                                    Damage                                    #
# ---------------------------------------------------------------------------- #
    gk() = GradyKippDamage{T}(        # flaws are distributed per body (Benz & Asphaug)
        E = T(53.1e9),
        m = 8.5,
        k = 3.0e39,
    )
    damage_inst = if damage isa AbstractDamage
        damage
    elseif damage === :grady_kipp
        gk()
    elseif damage === :yan_grady_kipp
        YanGradyKippDamage{T}(E = T(53.1e9), m = 8.5, k = 3.0e39)
    elseif damage === :grady_kipp_shear
        CombinedDamage(gk(), ShearDamage{T}())
    elseif damage === :no_damage
        NoDamage()
    else
        error("Unknown damage model for basalt: :$damage")
    end

# ---------------------------------------------------------------------------- #
#                                  Plasticity                                  #
# ---------------------------------------------------------------------------- #
    pl_inst = if plasticity isa AbstractPlasticity
        plasticity
    elseif plasticity === :lundborg
        LundborgPlasticity(Y0 = T(90e6), Ym = T(1.5e9), μi = T(1.5), μd = T(0.8), qψ = T(0.256))
    elseif plasticity === :collins
        CollinsPlasticity(Y0 = T(1e5), Ym = T(1.5e9), μi = T(tan(0.98)), μd = T(tan(0.675)))
    elseif plasticity === :none
        NullPlasticity()
    else
        error("Unknown plasticity model for basalt: :$plasticity")
    end

    # bulk reference density ρ_ref / α0 (default of SolidMaterial)
    return SolidMaterial(; eos = eos_inst, porosity, elasticity = el_inst,
                         plasticity = pl_inst, damage = damage_inst, viscosity)
end