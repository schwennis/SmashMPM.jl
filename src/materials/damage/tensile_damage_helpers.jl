# ---------------------------------------------------------------------------- #
#                Helpers shared by the tensile (Grady-Kipp) models              #
# ---------------------------------------------------------------------------- #
# Used by GradyKipp94Damage, GradyKipp95Damage and YanGradyKippDamage.


# Relaxation of the acting damage towards D with τ = lag dx / c (exact for constant D).
# Requires a field `lag` of the damage model; lag = 0: D_act = D (immediate response).
@inline function relax_acting_damage(dm, D_act::T, D::T, kin, c) where {T}
    iszero(dm.lag) && return D
    D_act >= D && return D
    τ = dm.lag * T(kin.dx) / max(T(c), eps(T))
    return D_act + (D - D_act) * (one(T) - exp(-T(kin.dt) / τ))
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