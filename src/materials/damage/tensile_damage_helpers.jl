# ---------------------------------------------------------------------------- #
#                Helpers shared by the tensile (Grady-Kipp) models              #
# ---------------------------------------------------------------------------- #
# Used by GradyKipp94Damage, GradyKipp95Damage and YanGradyKippDamage.


# Delayed damage (regularization with the bounded damage rate of Allix & Deü 1997):
#   The crack density D grows with the law of the model, but the stress is degraded with
#   an "acting" damage D_act that follows D with a bounded rate:
#       dD_act/dt = (1 - exp(-a (D - D_act))) / τ  <=  1/τ
#       τ = max(tau_c, min_cells Δx / c0)            c0: wave speed of the intact material
#   tau_c is a physical time. With the wave speed it introduces the length c tau_c,
#   which does not change with the grid. The grid has to resolve it, therefore the lower
#   bound: with min_cells = c0 / c_g (default if tau_c > 0) a crack needs at least the time Δx / c_g to
#   cross a cell. If the bound is active (coarse grids, large bodies) τ ∝ Δx again, i.e.
#   the delay is purely numerical.
#   Difference to Allix & Deü: there the damage rate is driven by the momentary load, here
#   by the stored, irreversible crack density D. D_act therefore keeps growing towards D
#   after unloading: cracks that have grown always reach the stress, only later. In this
#   respect the model is a viscous regularization with a second damage variable.
#   Why: D can grow from 0 to 1 within a fraction of Δx / c (many active or implicit
#   flaws). If the stress follows immediately, a particle sheds its load onto its neighbour
#   before elastic waves can redistribute it, the neighbour fails next, and the damage runs
#   as finger-like cracks along the diverging shock. A smaller time step does not help.
#   D_act acts on everything that concerns the stress: the deviator (degradation), the
#   tensile pressure, `is_fractured`, and yield surfaces that contain D (Collins, Lundborg)
#   through `strength_damage`. `damage_variable` (export) is D.
#
# Acting damage after one step. For constant D the rate law has an exact solution: with
# Δ = D - D_act, expm1(a Δ) decays like exp(-a t / τ). Thus D_act never overshoots D and
# the result does not depend on how the time is divided into steps.
# Requires the fields `tau_c`, `a` and `min_cells` of the damage model.
@inline function delayed_damage(dm::AbstractDamage, D_act::T, D::T, kin, c0) where {T}
    no_delay = iszero(dm.tau_c) && iszero(dm.min_cells)
    (no_delay || D_act >= D) && return D
    iszero(kin.dt) && return D_act                        # stress export
    a = T(dm.a)
    τ = max(T(dm.tau_c), T(dm.min_cells) * T(kin.dx) / max(T(c0), eps(T)))
    Δ = log1p(expm1(a * (D - D_act)) * exp(-a * T(kin.dt) / τ)) / a
    return max(D_act, D - Δ)
end

# Argument check of the constructors
function check_delay(model, tau_c, a, min_cells)
    tau_c >= 0     || throw(ArgumentError("$model: tau_c must be ≥ 0, got $tau_c"))
    min_cells >= 0 || throw(ArgumentError("$model: min_cells must be ≥ 0, got $min_cells"))
    0 < a <= 50    || throw(ArgumentError("$model: a must be in (0, 50], got $a"))   # exp(a) in Float32
    return nothing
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


# Effective tensile strain of Benz & Asphaug (1994 Eq. 39, 1995):
#   σ_dam = (1 - D_act) s - p_dam I,   p_dam = (1 - D_act) p (p < 0),  p (p ≥ 0)
#   ε = max_eig(σ_dam) / ((1 - D_act) E)
#     = (max_eig(s) - p) / E                for p ≤ 0  (tension)
#     = (max_eig(s) - p / (1 - D_act)) / E  for p > 0  (compression suppresses crack growth)
@inline function effective_tensile_strain(s::SMatrix{3, 3, T, 9}, p::T, D_act::T, E::T) where {T}
    g = one(T) - D_act
    if p > zero(T)
        g > zero(T) || return zero(T)
        p_eff = p / g
    else
        p_eff = p
    end
    return (max_principal_stress(s) - p_eff) / E
end