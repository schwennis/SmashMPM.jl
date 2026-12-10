# ---------------------------------------------------------------------------- #
#                            Grady-Kipp Damage Model                           #
# ---------------------------------------------------------------------------- #
# Explicit Weibull flaws after Benz & Asphaug, Icarus 107 (1994) 98 and
# Comput. Phys. Commun. 87 (1995) 253.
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
# Delayed stress response (lag > 0):
#   The crack density D grows as above, but the stress is degraded with an "acting"
#   damage D_act that relaxes towards D with the time constant τ = lag Δx / c:
#       D_act,{n+1} = D_act,n + (D_{n+1} - D_act,n) (1 - exp(-Δt / τ))
#   D_act acts on everything that concerns the stress: the deviator (degradation), the
#   tensile pressure, `is_fractured`, and yield surfaces that contain D (Collins, Lundborg)
#   through `strength_damage`. `damage_variable` (export, fracture contact) is D.
#   A particle whose flaws are activated keeps (part of) its load for ~τ instead of
#   dropping it within the step in which its trial stress crossed the thresholds.
#   Without it (lag = 0, D_act = D) the release is instantaneous; at CFL ~ 0.4 a
#   particle with n_act ≈ n_f goes from D = 0 to D = 1 within ONE step
#   (Δt n_f c_g / R_s > 1). The stress it sheds loads its neighbour in front, which
#   fails in the next step: the damage runs as radial "fingers" one particle wide
#   behind the diverging shock. Yan et al. (2026, Sec. 4.1.5) degrade the stress
#   one step later and describe exactly this filtering (viscous-like) effect. A lag
#   in physical time (τ ∝ Δx / c) has the same effect, but does not depend on the
#   time step (a one-step lag vanishes for Δt -> 0).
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
struct GradyKippDamage{T, V<:AbstractVector{Float32}} <: AbstractDamage
    E::T                    # Young's modulus
    m::Float64              # Weibull exponent
    k::Float64              # Weibull coefficient (1/m^3)
    cg_factor::T            # crack growth speed c_g = cg_factor * c_l
    rs_factor::T            # growth length R_s = rs_factor * dx
    D_frac::T               # D_act >= D_frac: particle counts as fractured (isotropic F, no q in expansion)
    J_max::T                # upper bound of det F for fractured particles
    lag::T                  # delay of the stress response τ = lag * dx / c (0: immediate)
    flaws::V                # activation strains of all particles (CSR), filled by init_states
end

"""
    GradyKippDamage{T}(; E, m, k, cg_factor = 0.4, rs_factor = 1.5, D_frac = 0.99, J_max = 10,
                       lag = 0)

Grady-Kipp damage with explicit Weibull flaws (Benz & Asphaug 1994, 1995).

`rs_factor` sets the length over which a crack grows, R_s = rs_factor * dx. The
default 1.5 dx is the support radius of the quadratic B-spline, the MPM counterpart
of the SPH smoothing length used by miluphcuda (h ≈ 2.8 particle spacings; 1.5 dx
= 3 spacings at ppc_1d = 2). The former choice, the radius of the particle volume,
corresponds to rs_factor ≈ 0.31 at ppc_1d = 2.

`lag` delays the response of the stress to the damage by the time constant
τ = lag * dx / c (c: longitudinal wave speed of the particle). `lag = 0` degrades the
stress immediately (previous behaviour). `lag ≈ 0.5` corresponds to the one-step
delay of Yan et al. (2026) at CFL ≈ 0.4, but stays the same in physical time when
the CFL number is changed.

The flaws are distributed when the body is built (`init_states`), the instance
created here has none yet.
"""
function GradyKippDamage{T}(; E, m, k, cg_factor = 0.4, rs_factor = 1.5, D_frac = 0.99, J_max = 10.0,
                            lag = 0.0, flaws::AbstractVector{Float32} = Float32[]) where {T}
    lag >= 0 || throw(ArgumentError("GradyKippDamage: lag must be ≥ 0, got $lag"))
    return GradyKippDamage(T(E), Float64(m), Float64(k), T(cg_factor), T(rs_factor), T(D_frac), T(J_max),
                           T(lag), flaws)
end

# The flaw array has to move to the device (CuArray -> CuDeviceArray in the kernel)
Adapt.@adapt_structure GradyKippDamage

struct GradyKippState{T}
    D::T                # crack density (damage variable of the flaw model)
    D_act::T            # damage that degrades the stress (= D for lag = 0)
    first_flaw::Int32   # index of the first flaw of the particle in dm.flaws
    n_flaws::Int32      # number of flaws of the particle (0: flawless, never damaged)
end

# State without delay (D_act = D), e.g. for tests and hand-made states
GradyKippState(D::T, first_flaw::Integer, n_flaws::Integer) where {T<:Real} =
    GradyKippState(D, D, Int32(first_flaw), Int32(n_flaws))


# Flawless state, used for type inference and if no flaws are distributed
init_state(::GradyKippDamage{T}) where {T} = GradyKippState(zero(T), zero(T), one(Int32), zero(Int32))

# A single particle cannot be initialized on its own: the flaws belong to the body
init_state(::GradyKippDamage, rng, n_p, V) =
    error("GradyKippDamage: the flaws are distributed over the whole body, " *
          "use init_states / initial_material_states instead of a per-particle initialization.")

"""
    init_states(dm::GradyKippDamage, rng, n_p, V) -> (dm_with_flaws, states)

Distributes the flaws over the `n_p` particles of a body with volume `V`
(Benz & Asphaug 1995) and returns the damage model holding the flaws together
with the states of all particles.
"""
function init_states(dm::GradyKippDamage{T}, rng, n_p::Integer, V::Real) where {T}
    flaws, first_flaw, n_flaws = distribute_flaws(rng, n_p, dm.k * Float64(V), dm.m)
    states = [GradyKippState(zero(T), zero(T), first_flaw[i], n_flaws[i]) for i in 1:n_p]
    dm_new = GradyKippDamage(dm.E, dm.m, dm.k, dm.cg_factor, dm.rs_factor, dm.D_frac, dm.J_max,
                             dm.lag, flaws)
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
    n_total < typemax(Int32) || error("GradyKippDamage: too many flaws ($n_total) for Int32 indices, split the body.")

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


damage_variable(st::GradyKippState) = st.D
@inline strength_damage(st::GradyKippState) = st.D_act     # the strength follows the delayed response

# Everything that concerns the stress uses the acting damage D_act
@inline degradation(::GradyKippDamage, st::GradyKippState) = one(st.D_act) - st.D_act
@inline is_fractured(dm::GradyKippDamage, st::GradyKippState) = st.D_act >= dm.D_frac

# Tension is degraded with (1 - D_act); fractured particles carry no tension at all.
# Otherwise the residual (1 - D_frac) of the cold Tillotson tension at J = J_max
# (-9 GPa nylon, -24 GPa basalt) would still pull fragments together. Compression
# is always transmitted.
@inline function degrade_pressure(dm::GradyKippDamage, st::GradyKippState, p)
    p < zero(p) || return p
    return is_fractured(dm, st) ? zero(p) : (one(st.D_act) - st.D_act) * p
end
@inline fractured_max_J(dm::GradyKippDamage) = dm.J_max


# Relaxation of the acting damage towards D with τ = lag dx / c (exact for constant D)
@inline function relax_acting_damage(dm, D_act::T, D::T, kin, c) where {T}
    iszero(dm.lag) && return D
    D_act >= D && return D
    τ = dm.lag * T(kin.dx) / max(T(c), eps(T))
    return D_act + (D - D_act) * (one(T) - exp(-T(kin.dt) / τ))
end

# s is the UNDEGRADED deviator of t_{n+1}, ctx.p the undegraded pressure: ε = σ_max / E
# with the stress of the undamaged material (= σ_damaged / ((1 - D) E) of Benz & Asphaug
# when the whole tensor is degraded, correct also for yield surfaces that contain D).
@inline function update_damage(dm::GradyKippDamage, st::GradyKippState{T}, s, Δεp, ctx) where {T}
    n_f = st.n_flaws
    n_f > zero(Int32) || return st                      # flawless particle
    kin, c = ctx.kin, ctx.c

    # local tensile strain from the UNDAMAGED stress (s undegraded, ctx.p undegraded):
    # ε = σ_max / E. Benz & Asphaug write σ_damaged / ((1 - D) E), which is the same only
    # if the whole tensor is scaled with (1 - D); with a yield surface that contains D
    # (Lundborg, Collins: deviator not degraded) that form overestimated ε by 1/(1 - D)
    # and accelerated the damage itself.
    σ     = s - T(ctx.p) * I
    ε_eff = max_principal_stress(σ) / dm.E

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

    D_act = relax_acting_damage(dm, st.D_act, D, kin, c)  # also relaxes when no flaw grows
    return GradyKippState(D, D_act, st.first_flaw, st.n_flaws)
end


# Largest eigenvalue of a symmetric 3x3 matrix (analytic, GPU-safe)
@inline function max_principal_stress(σ::SMatrix{3,3,T,9}) where {T}
    q  = tr(σ) / 3
    p1 = σ[1,2]^2 + σ[1,3]^2 + σ[2,3]^2
    p2 = (σ[1,1] - q)^2 + (σ[2,2] - q)^2 + (σ[3,3] - q)^2 + 2p1
    p  = sqrt(p2 / 6)
    iszero(p) && return q

    r = clamp(det((σ - q * I) / p) / 2, -one(T), one(T))
    return q + 2p * cos(acos(r) / 3)
end