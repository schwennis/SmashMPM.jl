# ---------------------------------------------------------------------------- #
#               Fracture contact: pair impulses (projected Gauss-Seidel)        #
# ---------------------------------------------------------------------------- #
# Multi-field contact for impact and fragmentation. Every contact group (body
# or welded bodies) gets up to three velocity fields:
#
#   base   (B)   intact particles                               always
#   split  (B′)  intact particles on the other side of a crack  split = true
#   dust   (C)   completely damaged particles (is_fractured)    dust  = true
#
# Which field a particle writes to is decided per (particle, node) in the P2G
# (src/contact/fracture_fields.jl); mixing only happens inside a field. After
# the kick, every node corrects all of its fields at once (this file):
#
#   pairs    all (a, b) with m_a, m_b ≥ min_frac · m_I
#   normal   n_ab = (g_a - g_b) / |g_a - g_b|       (g: outward mass gradients,
#            n_ab points from a to b, n_ba = -n_ab)
#   PGS with accumulated impulses λ_ab ≥ 0 per pair:
#       vn    = (v_a - v_b) · n_ab                  > 0: a approaches b
#       λ_new = max(λ + m_red vn, 0),  m_red = m_a m_b / (m_a + m_b)
#       p_a  -= (λ_new - λ) n_ab,   p_b += (λ_new - λ) n_ab
#     plus a tangential impulse λ_t per pair, limited to |λ_t| ≤ μ_ab λ_ab
#     (Coulomb), until the largest impulse change is below tol · max |p|.
#
# This solves  min Σ_f ½ m_f |v_f' - v_f|²  s.t. (v_a' - v_b') · n_ab ≤ 0, λ_ab ≥ 0
# (plus the friction cone). Every impulse acts with ±λ on two fields at the same
# node: momentum and angular momentum are exact. Separating pairs keep λ = 0
# (no extra approach test). For two fields the result is Bardenhagen's
# correction (normal part and Coulomb friction).
#
# Energy: v_cm of the node is unchanged, so the loss is evaluated relative to it
# (Galilean invariant, no cancellation in Float32 at km/s):
#   ΔE = Σ_f ½ m_f |v_f - v_cm|² (before) - Σ_f ½ m_f |v_f' - v_cm|² (after) ≥ 0
# With heating it goes to e_mix of the fields by mass share m_f / m_I.
#
# Field layout (field index f = 1, 2, ...): K = 1 + split + dust fields per
# group, group-major: f = (group - 1) K + kind + 1, kind 0 = base, then split,
# then dust. The friction coefficient of a pair follows from the kinds:
#   μ_dust   if one of the two is a dust field
#   μ_crack  base against split of the same group (crack flanks)
#   μ_body   fields of different groups (e.g. projectile against target)
# ---------------------------------------------------------------------------- #
"""
    FractureContact(; μ_body = 0.0, μ_crack = 0.6, μ_dust = 0.6, split = true, dust = true,
                      D_split = 0.5, min_frac = 1e-3, max_iter = 30, tol = 1e-10,
                      normals = SplineMassGradient())

Multi-field contact for impact and fragmentation. Every contact group gets a
base field and optionally a dust field (`dust`: completely damaged particles)
and a crack side field (`split`: intact particles at damaged nodes are split by
the sign of ∇D_p · ∇D_I, damage field gradient partitioning after Homel &
Herbold 2017). At every node all field pairs are corrected together by
projected Gauss-Seidel with momentum conserving pair impulses and Coulomb
friction per kind of pair.

- `μ_body`:   between fields of different contact groups
- `μ_crack`:  between the two sides of a crack (base / split of one group)
- `μ_dust`:   between a dust field and any other field
- `D_split`:  a node counts as damaged if the largest particle damage there is ≥ D_split
- `min_frac`: a field takes part at a node if it has ≥ min_frac of the node mass
- `max_iter`, `tol`: PGS sweeps and relative tolerance (impulse / max |p|)

With `split = false, dust = false` every group has one field (pair contact of
the bodies only).
"""
struct FractureContact{T, NS <: AbstractNormals} <: AbstractContact
    μ_body::T
    μ_crack::T
    μ_dust::T
    split::Bool
    dust::Bool
    D_split::T
    min_frac::T
    max_iter::Int
    tol::T
    normals::NS
end

function FractureContact(; μ_body::Real = 0.0, μ_crack::Real = 0.6, μ_dust::Real = 0.6,
                         split::Bool = true, dust::Bool = true, D_split::Real = 0.5,
                         min_frac::Real = 1e-3, max_iter::Integer = 30, tol::Real = 1e-10,
                         normals::AbstractNormals = SplineMassGradient())
    all(>=(0), (μ_body, μ_crack, μ_dust)) ||
        throw(ArgumentError("FractureContact: friction coefficients must be ≥ 0"))
    0 < D_split <= 1  || throw(ArgumentError("FractureContact: D_split must be in (0, 1], got $D_split"))
    0 <= min_frac < 1 || throw(ArgumentError("FractureContact: min_frac must be in [0, 1), got $min_frac"))
    max_iter >= 1     || throw(ArgumentError("FractureContact: max_iter must be ≥ 1"))
    μb, μc, μd, Ds, mf, tl = promote(float(μ_body), float(μ_crack), float(μ_dust),
                                     float(D_split), float(min_frac), float(tol))
    return FractureContact(μb, μc, μd, split, dust, Ds, mf, Int(max_iter), tl, normals)
end

contact_normals(c::FractureContact) = c.normals

# ---- field layout ----------------------------------------------------------- #
"""Number of fields per contact group: base (+ split) (+ dust)."""
@inline fields_per_group(c::FractureContact) = 1 + Int(c.split) + Int(c.dust)

"""Field kinds (local slot within a group): base = 0, split = 1, dust = 1 + split."""
@inline split_slot(c::FractureContact) = 1
@inline dust_slot(c::FractureContact)  = 1 + Int(c.split)

@inline _field_slot(c::FractureContact, f)  = (f - 1) % fields_per_group(c)
@inline _field_group(c::FractureContact, f) = (f - 1) ÷ fields_per_group(c) + 1
@inline _is_dust(c::FractureContact, f)     = c.dust & (_field_slot(c, f) == dust_slot(c))

@inline function _pair_μ(c::FractureContact, a, b, ::Type{T}) where {T}
    (_is_dust(c, a) | _is_dust(c, b))       && return T(c.μ_dust)
    _field_group(c, a) == _field_group(c, b) && return T(c.μ_crack)
    return T(c.μ_body)
end


# ---------------------------------------------------------------------------- #
#                              Node law (device)                               #
# ---------------------------------------------------------------------------- #
# All N(N-1)/2 pairs as a compile-time tuple. The Gauss-Seidel sweep is a plain
# loop over the pair index with SVector state (runtime indices into small static
# vectors): one loop body for any N. A fully unrolled sweep compiles in O(pairs²)
# and took about a minute for 6 fields.
@generated function _field_pairs(::Val{N}) where {N}
    pairs = Tuple((a, b) for a in 1:N for b in a+1:N)
    return :($pairs)
end

@inline function contact_node(c::FractureContact, m::NTuple{N, T},
                              p::NTuple{N, SVector{3, T}}, g::NTuple{N, SVector{3, T}},
                              stage::Union{BeforeKick, AfterKickNode}) where {N, T}
    cut   = sqrt(floatmin(T))
    zv    = zero(SVector{3, T})
    M     = sum(m)
    v_cm  = sum(p) / M
    m_min = max(T(c.min_frac) * M, cut)

    # pair constants: active?, normal a -> b, reduced mass, friction coefficient
    pairs = _field_pairs(Val(N))
    data  = map(pairs) do (a, b)
        d  = g[a] - g[b]
        dn = norm(d)
        active = (m[a] >= m_min) & (m[b] >= m_min) & (dn > cut)
        n      = active ? d / dn : zv
        m_red  = active ? m[a] * m[b] / (m[a] + m[b]) : zero(T)
        (active, n, m_red, _pair_μ(c, a, b, T))
    end

    NP  = length(pairs)
    mv  = SVector{N, T}(m)
    pv  = SVector{N, SVector{3, T}}(p)
    λn  = zero(SVector{NP, T})
    λt  = SVector{NP, SVector{3, T}}(ntuple(_ -> zv, Val(NP)))
    tol = max(T(c.tol), 4 * eps(T)) * maximum(norm, p)
    for _ in 1:c.max_iter
        dmax = zero(T)
        for q in 1:NP
            active, n, m_red, μ = data[q]
            active || continue
            a, b   = pairs[q]
            ln, lt = λn[q], λt[q]

            # normal: remove the approach, only repulsive impulses (λ ≥ 0)
            vrel   = pv[a] / mv[a] - pv[b] / mv[b]
            ln_new = max(ln + m_red * dot(vrel, n), zero(T))
            dn     = (ln_new - ln) * n
            pv     = setindex(setindex(pv, pv[a] - dn, a), pv[b] + dn, b)

            # tangential: remove the slip, limited to the Coulomb cone |λ_t| ≤ μ λ_n
            vrel   = pv[a] / mv[a] - pv[b] / mv[b]
            vt     = vrel - dot(vrel, n) * n
            lt_try = lt + m_red * vt
            lim    = ln_new > 0 ? μ * ln_new : zero(T)     # no contact: no friction (also μ = Inf)
            nt     = norm(lt_try)
            lt_new = nt > lim ? lt_try * (lim / nt) : lt_try
            dt     = lt_new - lt
            pv     = setindex(setindex(pv, pv[a] - dt, a), pv[b] + dt, b)

            λn   = setindex(λn, ln_new, q)
            λt   = setindex(λt, lt_new, q)
            dmax = max(dmax, abs(ln_new - ln), norm(dt))
        end
        dmax <= tol && break
    end
    p_new = Tuple(pv)

    # heat, shared by mass (ΔE assigned once: the closure below must not capture a
    # reassigned variable, GPU / no boxing)
    ΔE = stage isa AfterKickNode ? _friction_work(pairs, data, λt, mv, SVector{N, SVector{3, T}}(stage.p_before), pv) :
                                   _kinetic_loss(m, p, p_new, v_cm, cut)
    heat = map(m_f -> ΔE * (m_f / M), m)
    return p_new, heat
end

# impact: kinetic energy lost, relative to the (unchanged) v_cm
@inline function _kinetic_loss(m::NTuple{N, T}, p, p_new, v_cm, cut) where {N, T}
    dE = map(m, p, p_new) do m_f, p_f, pn_f
        m_f > cut || return zero(T)
        a = p_f  / m_f - v_cm
        b = pn_f / m_f - v_cm
        T(0.5) * m_f * (dot(a, a) - dot(b, b))
    end
    return sum(dE)
end

# contact force: only the friction work, W = Σ_pairs λ_t · v̄_rel,t with the slip of the
# step v̄_rel = ½ (v_rel,before + v_rel,final), v_rel = v_a - v_b (before: the state
# before the kick, which satisfies the contact as the final one; the kicked state
# carries the reaction velocities of the edge nodes).
@inline function _friction_work(pairs, data, λt, mv, pv0::SVector{N, SVector{3, T}}, pv::SVector{N, SVector{3, T}}) where {N, T}
    W = zero(T)
    for q in 1:length(pairs)
        active, n = data[q][1], data[q][2]
        active || continue
        a, b = pairs[q]
        v̄  = T(0.5) * ((pv0[a] + pv[a]) / mv[a] - (pv0[b] + pv[b]) / mv[b])
        W += dot(λt[q], v̄ - dot(v̄, n) * n)
    end
    return max(W, zero(T))
end
