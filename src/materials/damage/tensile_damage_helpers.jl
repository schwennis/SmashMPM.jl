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