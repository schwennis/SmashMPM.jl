# ---------------------------------------------------------------------------- #
#                   Kinematics and the ConstitutiveContext                     #
# ---------------------------------------------------------------------------- #
# The components of a SolidMaterial (EoS, porosity, elasticity, plasticity,
# damage, viscosity) never talk to each other directly. Everything a component
# may need from the others is collected ONCE per constitutive update by the
# pipeline into an immutable `ConstitutiveContext` and handed to the components:
#
#     component  --reads-->  ConstitutiveContext  <--filled by--  material_model
#     component  --writes->  its OWN state only
#
# A new model only depends on the fields of the context, not on the types of the other
# components.
#
# All fields are scalars of the kinematics precision T (plus the Kinematics), so
# the struct is isbits and lives in registers inside the GPU kernel.
# ---------------------------------------------------------------------------- #

"""
    Kinematics(F, C, V0, m, dt, dx)

Kinematic input of one particle and step: (regularized) deformation gradient
F_{n+1}, velocity gradient C = ∇v, reference volume V0, mass m, time step dt and
grid spacing dx.
"""
struct Kinematics{T}
    F::SMatrix{3, 3, T, 9}
    C::SMatrix{3, 3, T, 9}
    V0::T
    m::T
    dt::T
    dx::T
end

"""
    ConstitutiveContext{T}

Read-only snapshot of the thermodynamic and kinematic state of ONE constitutive
update t_n -> t_{n+1}. Not a particle and not stored.

| field         | meaning                                                                  |
|:--------------|:-------------------------------------------------------------------------|
| `kin`         | `Kinematics` (F_{n+1} regularized, C, V0, m, dt, dx)                      |
| `J`, `J_n`    | det F_{n+1}, det F_n                                                      |
| `ρ0`, `ρ`     | reference (bulk) density m / V0, bulk density ρ0 / J                     |
| `ρ_e`         | density the EoS sees, f_ρ ρ (`volumetric_coupling`)                       |
| `α`           | distension of t_{n+1} (1 without porosity)                                |
| `e`           | specific internal energy e_n (incl. the heat of the transfer)            |
| `p`           | bulk pressure at the NEW density with the OLD energy, NOT degraded       |
| `K`           | bulk modulus ∂p/∂ln(ρ_e) of that pressure                                 |
| `temperature` | temperature of the EoS (0 if the EoS has none)                           |
| `c`           | longitudinal wave speed of t_n                                           |
| `c0`          | longitudinal wave speed of the intact reference state (constant)         |
| `D`           | damage of t_n that acts on the strength (`strength_damage`, 0 without)   |
| `εp`          | equivalent plastic strain of t_n (0 without plasticity)                  |

The return map is the exception: it gets a copy of the context in which `p` is the ACTING
pressure (`acting_pressure`). After a plastic volume change `ρ_e`, `p`, `K` and `temperature`
are re-evaluated before the damage update.

`p` is evaluated at the NEW density: strength and damage act on the new deviator
s_{n+1}, so they need a pressure of the same time level (with p_n a particle that
is compressed by a shock front in one step would see s_{n+1} but p ≈ 0 and look
like it is in tension).

Components read the fields by name, so unit tests may also pass a NamedTuple with
the fields the component needs.
"""
struct ConstitutiveContext{T}
    kin::Kinematics{T}
    J::T
    J_n::T
    ρ0::T
    ρ::T
    ρ_e::T
    α::T
    e::T
    p::T
    K::T
    temperature::T
    c::T
    c0::T
    D::T
    εp::T
end

"""
    ConstitutiveContext(kin; J_n = det(kin.F), ρ_e = ρ, α = 1, e = 0, p = 0, K = 0,
                        temperature = 0, c = 0, c0 = c, D = 0, εp = 0)

Convenience constructor (unit tests, single component checks). J, ρ0 and ρ follow
from the kinematics.
"""
function ConstitutiveContext(kin::Kinematics{T}; J_n = det(kin.F), ρ_e = nothing, α = one(T),
                             e = zero(T), p = zero(T), K = zero(T), temperature = zero(T),
                             c = zero(T), c0 = c, D = zero(T), εp = zero(T)) where {T}
    J  = det(kin.F)
    ρ0 = kin.m / kin.V0
    ρ  = ρ0 / J
    return ConstitutiveContext{T}(kin, J, T(J_n), ρ0, ρ, T(something(ρ_e, ρ)), T(α), T(e), T(p), T(K),
                                  T(temperature), T(c), T(c0), T(D), T(εp))
end

"Copy of `ctx` with the thermodynamic quantities of a re-evaluated EoS."
@inline with_thermo(ctx::ConstitutiveContext{T}, ρ_e, p, K, temperature) where {T} =
    ConstitutiveContext{T}(ctx.kin, ctx.J, ctx.J_n, ctx.ρ0, ctx.ρ, T(ρ_e), ctx.α, ctx.e, T(p), T(K),
                           T(temperature), ctx.c, ctx.c0, ctx.D, ctx.εp)


# ---------------------------------------------------------------------------- #
#                         Derived kinematic quantities                         #
# ---------------------------------------------------------------------------- #
"Rate of deformation D = sym(∇v)."
@inline strain_rate(kin::Kinematics{T}) where {T} = (kin.C + kin.C') * T(0.5)
@inline strain_rate(ctx) = strain_rate(ctx.kin)

"Equivalent (von Mises) strain rate √(2/3 D':D'), e.g. for rate dependent strength (JH2, Johnson-Cook)."
@inline function equivalent_strain_rate(ctx)
    D  = strain_rate(ctx)
    Dd = D - (tr(D) / 3) * I
    return sqrt(2 * dot(Dd, Dd) / 3)
end