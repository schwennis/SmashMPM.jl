# Grady-Kipp damage, Benz & Asphaug (1995) variant. Theory: docs/theory/grady_kipp95.md

# Weibull parameters stay Float64 (host only): k easily exceeds floatmax(Float32).
struct GradyKipp95Damage{T, V<:AbstractVector{Float32}} <: AbstractDamage
    E::T                    # Young's modulus
    m::Float64              # Weibull exponent
    k::Float64              # Weibull coefficient (1/m^3)
    cg_factor::T            # crack growth speed c_g = cg_factor * c_l
    rs_factor::T            # growth length R_s = rs_factor * dx
    D_frac::T               # D_act >= D_frac: particle counts as fractured (isotropic F, no q in expansion)
    J_max::T                # upper bound of det F for fractured particles
    tau_c::T                # delayed damage: 1 / (maximum rate of D_act) in s
    a::T                    # delayed damage: sharpness of the rate limit
    min_cells::T            # lower bound of the delay, τ >= min_cells * dx / c0
    flaws::V                # activation strains of all particles (CSR), filled by init_states
end

"""
    GradyKipp95Damage{T}(; E, m, k, cg_factor = 0.4, rs_factor = 1.5, D_frac = 0.99, J_max = 10,
                       tau_c = 0, a = 10, min_cells = tau_c > 0 ? 1 / cg_factor : 0)

Grady-Kipp damage with explicit Weibull flaws in the variant of Benz & Asphaug (1995):
all flaws of the body are explicit, several per particle.

- `E`:         Young's modulus
- `m`, `k`:    Weibull exponent and coefficient (1/m³)
- `cg_factor`: crack growth speed c_g = cg_factor * c_l
- `rs_factor`: crack growth length R_s = rs_factor * dx (default: support radius of the
  quadratic B-spline)
- `D_frac`:    a particle with D_act ≥ D_frac counts as fractured
- `J_max`:     upper bound of det F for fractured particles
- `tau_c`, `min_cells`: delay of the damage that degrades the stress,
  τ = max(tau_c, min_cells * dx / c0). Both 0 (default): no delay
- `a`:         sharpness of the rate limit (large: almost constant rate 1/τ)

The instance has no flaws yet, `init_states` distributes them when the body is built.
Theory and calibrated values: docs/theory/grady_kipp95.md
"""
function GradyKipp95Damage{T}(; E, m, k, cg_factor = 0.4, rs_factor = 1.5, D_frac = 0.99, J_max = 10.0,
                            tau_c = 0.0, a = 10.0, min_cells = tau_c > 0 ? 1 / cg_factor : 0.0,
                            flaws::AbstractVector{Float32} = Float32[]) where {T}
    check_delay("GradyKipp95Damage", tau_c, a, min_cells)
    return GradyKipp95Damage(T(E), Float64(m), Float64(k), T(cg_factor), T(rs_factor), T(D_frac), T(J_max),
                           T(tau_c), T(a), T(min_cells), flaws)
end

Adapt.@adapt_structure GradyKipp95Damage

struct GradyKipp95State{T}
    D::T                # crack density (damage variable of the flaw model)
    D_act::T            # damage that degrades the stress (= D without delay)
    first_flaw::Int32   # index of the first flaw of the particle in dm.flaws
    n_flaws::Int32      # number of flaws of the particle (0: flawless, never damaged)
end

# State without delay (D_act = D)
GradyKipp95State(D::T, first_flaw::Integer, n_flaws::Integer) where {T<:Real} =
    GradyKipp95State(D, D, Int32(first_flaw), Int32(n_flaws))

# Flawless state, used for type inference and if no flaws are distributed
init_state(::GradyKipp95Damage{T}) where {T} = GradyKipp95State(zero(T), zero(T), one(Int32), zero(Int32))

# A single particle cannot be initialized on its own: the flaws belong to the body
init_state(::GradyKipp95Damage, rng, n_p, V) =
    error("GradyKipp95Damage: the flaws are distributed over the whole body, " *
          "use init_states / initial_material_states instead of a per-particle initialization.")

"""
    init_states(dm::GradyKipp95Damage, rng, n_p, V) -> (dm_with_flaws, states)

Distributes the flaws over the `n_p` particles of a body with volume `V`
(Benz & Asphaug 1995) and returns the damage model holding the flaws together
with the states of all particles.
"""
function init_states(dm::GradyKipp95Damage{T}, rng, n_p::Integer, V::Real) where {T}
    flaws, first_flaw, n_flaws = distribute_flaws(rng, n_p, dm.k * Float64(V), dm.m)
    states = [GradyKipp95State(zero(T), zero(T), first_flaw[i], n_flaws[i]) for i in 1:n_p]
    dm_new = GradyKipp95Damage(dm.E, dm.m, dm.k, dm.cg_factor, dm.rs_factor, dm.D_frac, dm.J_max,
                             dm.tau_c, dm.a, dm.min_cells, flaws)
    return dm_new, states
end

"""
    distribute_flaws(rng, n_p, kV, m) -> (flaws, first_flaw, n_flaws)

Benz & Asphaug (1995): flaw j = 1, 2, ... gets the activation strain
ε_j = (j / kV)^(1/m) and is assigned to a random particle, until every particle has
at least one flaw. CSR result: the flaws of particle i are
`flaws[first_flaw[i] : first_flaw[i] + n_flaws[i] - 1]`, sorted ascending.

The same random numbers are drawn twice (count, then write), which avoids a list of
all flaw owners.
"""
function distribute_flaws(rng, n_p::Integer, kV::Float64, m::Float64)
    rng_replay = copy(rng)

    # 1. pass: count
    n_flaws = zeros(Int32, n_p)
    n_empty = n_p
    n_total = 0
    while n_empty > 0
        i = rand(rng, 1:n_p)
        n_empty -= iszero(n_flaws[i])
        n_flaws[i] += one(Int32)
        n_total += 1
    end
    n_total < typemax(Int32) || error("GradyKipp95Damage: too many flaws ($n_total) for Int32 indices, split the body.")

    first_flaw = Vector{Int32}(undef, n_p)
    offset = one(Int32)
    for i in 1:n_p
        first_flaw[i] = offset
        offset += n_flaws[i]
    end

    # 2. pass: write; increasing j keeps the flaws of every particle sorted
    flaws = Vector{Float32}(undef, n_total)
    slot  = copy(first_flaw)
    inv_m = 1 / m
    for j in 1:n_total
        i = rand(rng_replay, 1:n_p)
        flaws[slot[i]] = Float32((j / kV)^inv_m)
        slot[i] += one(Int32)
    end
    return flaws, first_flaw, n_flaws
end


damage_variable(st::GradyKipp95State) = st.D
@inline strength_damage(st::GradyKipp95State) = st.D_act

# Everything that concerns the stress uses D_act, not D
@inline degradation(::GradyKipp95Damage, st::GradyKipp95State) = one(st.D_act) - st.D_act
@inline is_fractured(dm::GradyKipp95Damage, st::GradyKipp95State) = st.D_act >= dm.D_frac

# Fractured particles carry no tension at all: the residual (1 - D_frac) of the cold
# Tillotson tension at J_max (-24 GPa for basalt) would still pull fragments together.
@inline function degrade_pressure(dm::GradyKipp95Damage, st::GradyKipp95State, p)
    p < zero(p) || return p
    return is_fractured(dm, st) ? zero(p) : (one(st.D_act) - st.D_act) * p
end
@inline fractured_max_J(dm::GradyKipp95Damage) = dm.J_max


# s and ctx.p are the UNDEGRADED stress of t_{n+1}
@inline function update_damage(dm::GradyKipp95Damage, st::GradyKipp95State{T}, s, Δεp, ctx) where {T}
    n_f = st.n_flaws
    n_f > zero(Int32) || return st                      # flawless particle
    kin, c = ctx.kin, ctx.c

    ε_eff = effective_tensile_strain(s, T(ctx.p), st.D_act, T(dm.E))

    D = st.D

    # the thresholds are sorted: stop at the first one that is not reached
    flaws = dm.flaws
    i0    = st.first_flaw
    if @inbounds(ε_eff > flaws[i0])
        n_act = one(Int32)
        @inbounds while n_act < n_f && ε_eff > flaws[i0 + n_act]
            n_act += one(Int32)
        end

        R_s  = dm.rs_factor * kin.dx
        ΔD13 = kin.dt * n_act * dm.cg_factor * c / R_s

        # damage never heals, but may only grow up to the fraction of active flaws
        D13 = cbrt(D)
        D13 = max(D13, min(D13 + ΔD13, cbrt(T(n_act) / T(n_f))))
        D   = D13^3
    end

    D_act = delayed_damage(dm, st.D_act, D, kin, ctx.c0)  # also follows when no flaw grows
    return GradyKipp95State(D, D_act, st.first_flaw, st.n_flaws)
end
