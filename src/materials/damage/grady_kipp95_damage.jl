# ---------------------------------------------------------------------------- #
#              Grady-Kipp Damage Model, Benz & Asphaug (1995) variant          #
# ---------------------------------------------------------------------------- #
# Explicit Weibull flaws after Benz & Asphaug, Comput. Phys. Commun. 87 (1995) 253
# (based on Icarus 107 (1994) 98, see GradyKipp94Damage for the original variant).
#
# Difference to the 1994 variant: ALL flaws of the body are explicit (several per
# particle, N_flaw ≈ n_p ln n_p), every active flaw adds one crack (factor n_act)
# and a particle can only be destroyed completely once all its flaws are active.
# There are no implicit (sub-particle) flaws.
#
# Flaw distribution (once per body, on the host):
#   The flaws j = 1, 2, 3, ... get the activation strains of the Weibull
#   distribution n(ε) = k ε^m of the whole body (volume V),
#       ε_j = (j / (k V))^(1/m),
#   and are each assigned to a randomly chosen particle, until every particle
#   has at least one flaw (on average N_flaw ≈ n_p ln n_p flaws in total).
#   The weakest flaw of the body is (1 / (k V))^(1/m), independent of n_p.
#
# Evolution (per particle):
#   ε       = σ_max / ((1 - D_act) E)               local tensile strain
#   n_act   = #{ flaws of the particle with ε_j < ε }
#   dD^⅓/dt = n_act c_g / R_s,   c_g = 0.4 c_l      (c_l: longitudinal wave speed)
#   R_s     = rs_factor Δx                          growth length, fixed per grid
#   D^⅓    <= (n_act / n_f)^⅓                       a particle is only completely
#                                                   destroyed once all its flaws are active
#
# Delayed damage (regularization with the bounded damage rate of Allix & Deü 1997):
#   The crack density D grows as above, but the stress is degraded with an "acting"
#   damage D_act that follows D with a bounded rate:
#       dD_act/dt = (1 - exp(-a (D - D_act))) / τ  <=  1/τ
#       τ = max(tau_c, min_cells Δx / c0)            c0: wave speed of the intact material
#   tau_c is a physical time. With the wave speed it introduces the length c tau_c,
#   which does not change with the grid. The grid has to resolve it, therefore the lower
#   bound: with min_cells = c0 / c_g (default) a crack needs at least the time Δx / c_g to
#   cross a cell. If the bound is active (coarse grids, large bodies) τ ∝ Δx again, i.e.
#   the delay is purely numerical.
#   Difference to Allix & Deü: there the damage rate is driven by the momentary load, here
#   by the stored, irreversible crack density D. D_act therefore keeps growing towards D
#   after unloading: cracks that have grown always reach the stress, only later. In this
#   respect the model is a viscous regularization with a second damage variable.
#   Why: with all n_f flaws active D grows from 0 to 1 within ≈ 0.3 Δx / c. If the stress
#   follows immediately, a particle sheds its load onto its neighbour before elastic waves
#   can redistribute it, the neighbour fails next, and the damage runs as finger-like
#   cracks along the diverging shock. A smaller time step does not help.
#   D_act acts on everything that concerns the stress: the deviator (degradation), the
#   tensile pressure, `is_fractured`, and yield surfaces that contain D (Collins, Lundborg)
#   through `strength_damage`. `damage_variable` (export) is D.
#
# Storage: the number of flaws differs from particle to particle. They are kept in
# ONE flat array of the damage model (CSR layout); the particle state only holds
# the index of its first flaw and the number of its flaws. The index travels with
# the particle when the particle arrays are reordered. Since the flaws are assigned
# in the order of increasing j, the thresholds of every particle are sorted.
# The thresholds are stored in Float32 (half the memory, the relative error of
# 6e-8 is irrelevant for a statistical threshold).
#
# The Weibull parameters are only needed for the sampling on the host and are
# kept in Float64, since k easily exceeds floatmax(Float32).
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

`rs_factor` sets the length over which a crack grows, R_s = rs_factor * dx. The
default 1.5 dx is the support radius of the quadratic B-spline, the MPM counterpart
of the SPH smoothing length used by miluphcuda (h ≈ 2.8 particle spacings; 1.5 dx
= 3 spacings at ppc_1d = 2). The former choice, the radius of the particle volume,
corresponds to rs_factor ≈ 0.31 at ppc_1d = 2.

`tau_c` (s) and `min_cells` delay the damage that degrades the stress: it follows the crack
density with a rate of at most 1 / τ, τ = max(tau_c, min_cells * dx / c0), with the bounded
rate of Allix & Deü (1997) and the wave speed c0 of the intact material. `min_cells` alone
(`tau_c = 0`) is a purely numerical delay, e.g. for bodies of asteroid size. If both are 0
(default) the stress is degraded immediately. `a` sets how sharp the rate is limited: a large value gives an almost constant rate (complete failure after ≈ τ),
a small one an exponential relaxation with the time constant τ / a.
For the basalt target of Nakamura & Fujiwara (1991) tau_c = 1.45e-6, a = 10, k = 6e34 and
m = 8.5 give a largest fragment of 29 % at dx = 1.2 mm (measured: 31 %). These are fitted
values and no material constants.

The flaws are distributed when the body is built (`init_states`), the instance
created here has none yet.
"""
function GradyKipp95Damage{T}(; E, m, k, cg_factor = 0.4, rs_factor = 1.5, D_frac = 0.99, J_max = 10.0,
                            tau_c = 0.0, a = 10.0, min_cells = tau_c > 0 ? 1 / cg_factor : 0.0,
                            flaws::AbstractVector{Float32} = Float32[]) where {T}
    tau_c >= 0     || throw(ArgumentError("GradyKipp95Damage: tau_c must be ≥ 0, got $tau_c"))
    min_cells >= 0 || throw(ArgumentError("GradyKipp95Damage: min_cells must be ≥ 0, got $min_cells"))
    0 < a <= 50    || throw(ArgumentError("GradyKipp95Damage: a must be in (0, 50], got $a"))   # exp(a) in Float32
    return GradyKipp95Damage(T(E), Float64(m), Float64(k), T(cg_factor), T(rs_factor), T(D_frac), T(J_max),
                           T(tau_c), T(a), T(min_cells), flaws)
end

# The flaw array has to move to the device (CuArray -> CuDeviceArray in the kernel)
Adapt.@adapt_structure GradyKipp95Damage

struct GradyKipp95State{T}
    D::T                # crack density (damage variable of the flaw model)
    D_act::T            # damage that degrades the stress (= D without delay)
    first_flaw::Int32   # index of the first flaw of the particle in dm.flaws
    n_flaws::Int32      # number of flaws of the particle (0: flawless, never damaged)
end

# State without delay (D_act = D), e.g. for tests and hand-made states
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

Two passes over the same random numbers (copy of the rng): the first one counts
the flaws per particle, the second one writes them. Thus no N_flaw sized list of
owners is needed.
"""
function distribute_flaws(rng, n_p::Integer, kV::Float64, m::Float64)
    rng_replay = copy(rng)

    # 1. pass: number of flaws per particle, until no particle is left without one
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

    # offsets of the particles in the flat array
    first_flaw = Vector{Int32}(undef, n_p)
    offset = one(Int32)
    for i in 1:n_p
        first_flaw[i] = offset
        offset += n_flaws[i]
    end

    # 2. pass: same draws again, flaw j goes to the next free slot of its particle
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
@inline strength_damage(st::GradyKipp95State) = st.D_act     # the strength follows the delayed response

# Everything that concerns the stress uses the acting damage D_act
@inline degradation(::GradyKipp95Damage, st::GradyKipp95State) = one(st.D_act) - st.D_act
@inline is_fractured(dm::GradyKipp95Damage, st::GradyKipp95State) = st.D_act >= dm.D_frac

# Tension is degraded with (1 - D_act); fractured particles carry no tension at all.
# Otherwise the residual (1 - D_frac) of the cold Tillotson tension at J = J_max
# (-9 GPa nylon, -24 GPa basalt) would still pull fragments together. Compression
# is always transmitted.
@inline function degrade_pressure(dm::GradyKipp95Damage, st::GradyKipp95State, p)
    p < zero(p) || return p
    return is_fractured(dm, st) ? zero(p) : (one(st.D_act) - st.D_act) * p
end
@inline fractured_max_J(dm::GradyKipp95Damage) = dm.J_max


# Acting damage after one step. For constant D the rate law has an exact solution: with
# Δ = D - D_act, expm1(a Δ) decays like exp(-a t / τ). Thus D_act never overshoots D and
# the result does not depend on how the time is divided into steps.
@inline function delayed_damage(dm::GradyKipp95Damage, D_act::T, D::T, kin, c0) where {T}
    no_delay = iszero(dm.tau_c) && iszero(dm.min_cells)
    (no_delay || D_act >= D) && return D
    iszero(kin.dt) && return D_act                        # stress export
    a = T(dm.a)
    τ = max(T(dm.tau_c), T(dm.min_cells) * T(kin.dx) / max(T(c0), eps(T)))
    Δ = log1p(expm1(a * (D - D_act)) * exp(-a * T(kin.dt) / τ)) / a
    return max(D_act, D - Δ)
end


# s is the UNDEGRADED deviator of t_{n+1}, ctx.p the undegraded pressure: ε = σ_max / E
# with the stress of the undamaged material (= σ_damaged / ((1 - D) E) of Benz & Asphaug
# when the whole tensor is degraded, correct also for yield surfaces that contain D).
@inline function update_damage(dm::GradyKipp95Damage, st::GradyKipp95State{T}, s, Δεp, ctx) where {T}
    n_f = st.n_flaws
    n_f > zero(Int32) || return st                      # flawless particle
    kin, c = ctx.kin, ctx.c

    # local tensile strain from the UNDAMAGED stress (s undegraded, ctx.p undegraded):
    # ε = σ_max / E. Benz & Asphaug write σ_damaged / ((1 - D) E), which is the same only
    # if the whole tensor is scaled with (1 - D); with a yield surface that contains D
    # (Lundborg, Collins: deviator not degraded) that form overestimated ε by 1/(1 - D)
    # and accelerated the damage itself.
    ε_eff = effective_tensile_strain(s, T(ctx.p), st.D_act, T(dm.E))

    D = st.D

    # number of active flaws: the thresholds are sorted, so counting stops at the
    # first one that is not reached
    flaws = dm.flaws
    i0    = st.first_flaw
    if @inbounds(ε_eff > flaws[i0])
        n_act = one(Int32)
        @inbounds while n_act < n_f && ε_eff > flaws[i0 + n_act]
            n_act += one(Int32)
        end

        # growth of the crack volume over the fixed length R_s (independent of the
        # current particle volume, like the constant smoothing length in SPH)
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