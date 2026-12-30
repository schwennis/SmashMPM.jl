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
# correction (normal part and Coulomb friction), solved in closed form.
#
# Work per node (src/contact/contact_nodes.jl): only the fields that take part are
# passed to contact_node, i.e. mostly 2 (closed form) or 3 (small unrolled PGS).
#
# Energy: v_cm of the node is unchanged, so the loss is evaluated relative to it
# (Galilean invariant, no cancellation in Float32 at km/s):
#   ΔE = Σ_f ½ m_f |v_f - v_cm|² (before) - Σ_f ½ m_f |v_f' - v_cm|² (after) ≥ 0
# With heating it goes to e_mix of the fields taking part, by mass share.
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
- `D_split`:  a node counts as damaged if its nodal damage D_I is ≥ D_split
- `min_frac`: a field takes part at a node if it has ≥ min_frac of the node mass
- `max_iter`, `tol`: PGS sweeps and relative tolerance (impulse / max |p|)

With `split = false, dust = false` every group has one field (pair contact of
the bodies only).
"""
struct FractureContact{T, SPLIT, DUST, NS <: AbstractNormals} <: AbstractContact
    μ_body::T
    μ_crack::T
    μ_dust::T
    D_split::T
    min_frac::T
    max_iter::Int
    tol::T
    normals::NS
end

# `split` and `dust` are type parameters: the code of an unused field kind is removed at
# compile time. They are still read as properties, `contact.split` / `contact.dust`.
@inline function Base.getproperty(c::FractureContact{T, SPLIT, DUST}, name::Symbol) where {T, SPLIT, DUST}
    name === :split && return SPLIT
    name === :dust  && return DUST
    return getfield(c, name)
end
Base.propertynames(::FractureContact) = (:split, :dust, fieldnames(FractureContact)...)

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
    return FractureContact{typeof(μb), split, dust, typeof(normals)}(μb, μc, μd, Ds, mf, Int(max_iter), tl, normals)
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
# All N(N-1)/2 pairs as a compile-time tuple.
@generated function _field_pairs(::Val{N}) where {N}
    pairs = Tuple((a, b) for a in 1:N for b in a+1:N)
    return :($pairs)
end

# x[a] and x[b] of all pairs, with constant indices (no run time indexing: that would
# move x to the stack, see `pick`)
@generated _pair_first(x::NTuple{N, Any}) where {N}  = Expr(:tuple, (:(x[$a]) for a in 1:N for b in a+1:N)...)
@generated _pair_second(x::NTuple{N, Any}) where {N} = Expr(:tuple, (:(x[$b]) for a in 1:N for b in a+1:N)...)

# A field takes part with at least min_frac of the node mass
@inline takes_part(c::FractureContact, m_f::T, M::T) where {T} = m_f >= max(T(c.min_frac) * M, sqrt(floatmin(T)))

# one pair (a, b): in contact?, normal a -> b, reduced mass, friction coefficient
struct ContactPair{T}
    active::Bool
    n::SVector{3, T}
    m_red::T
    μ::T
end

@inline contact_node(c::FractureContact, m::NTuple{N}, p, g, stage::Union{BeforeKick, AfterKickNode}) where {N} =
    contact_node(c, m, p, g, stage, ntuple(identity, Val(N)))

@inline function contact_node(c::FractureContact, m::NTuple{N, T},
                              p::NTuple{N, SVector{3, T}}, g::NTuple{N, SVector{3, T}},
                              stage::Union{BeforeKick, AfterKickNode}, ids::NTuple{N, Int}) where {N, T}
    cut   = sqrt(floatmin(T))
    M     = sum(m)
    v_cm  = sum(p) / M
    parts = map(m_f -> takes_part(c, m_f, M), m)
    m_inv = map((m_f, ok) -> ok ? inv(m_f) : zero(T), m, parts)

    fields = map(tuple, m, g, parts, ids)
    pairs  = map(_pair_first(fields), _pair_second(fields)) do (m_a, g_a, ok_a, id_a), (m_b, g_b, ok_b, id_b)
        d      = g_a - g_b
        dn     = norm(d)
        active = ok_a & ok_b & (dn > cut)
        ContactPair{T}(active, active ? d / dn : zero(d), active ? m_a * m_b / (m_a + m_b) : zero(T),
                       _pair_μ(c, id_a, id_b, T))
    end

    tol = max(T(c.tol), 4 * eps(T)) * maximum(norm, p)
    p_new, λn, λt = _solve_pairs(pairs, m_inv, p, tol, c.max_iter)

    # heat, shared by mass (ΔE assigned once: the closure below must not capture a
    # reassigned variable, GPU / no boxing)
    # AfterKick: the friction work of the sliding pairs (Nairn et al. 2018, see
    # _friction_work), at most the kinetic energy that the correction removes at
    # this node (safety bound: the contact never books more heat than it removes)
    ΔE = stage isa AfterKickNode ?
         min(_friction_work(pairs, λn, λt, m_inv, stage.p_before, p_new),
             max(_kinetic_loss(m, p, p_new, v_cm, cut), zero(T))) :
         _kinetic_loss(m, p, p_new, v_cm, cut)
    heat = map(m_f -> ΔE * (m_f / M), m)
    return p_new, heat
end


# ---- pair solver ------------------------------------------------------------ #
# One Gauss-Seidel update of a pair with the accumulated impulses λ_n, λ_t.
# Returns the momenta, the impulses and the size of their change. Without branches (GPU:
# the state stays in registers): an inactive pair has n = 0 and m_red = 0, a separating
# pair λ_n = 0 and thus λ_t = 0, both change nothing.
@inline function _update_pair(pair::ContactPair{T}, w_a, w_b, p_a, p_b, ln, lt) where {T}
    n, m_red = pair.n, pair.m_red

    # normal: remove the approach, only repulsive impulses (λ ≥ 0)
    vrel   = w_a * p_a - w_b * p_b
    vn     = dot(vrel, n)
    ln_new = max(ln + m_red * vn, zero(T))

    # tangential: remove the slip, limited to the Coulomb cone |λ_t| ≤ μ λ_n. The normal
    # impulse above does not change the slip.
    lt_try = lt + m_red * (vrel - vn * n)
    lim    = ifelse(ln_new > 0, pair.μ * ln_new, zero(T))       # no contact: no friction (also μ = Inf)
    nt     = norm(lt_try)
    lt_new = ifelse(nt > lim, lim / nt, one(T)) * lt_try

    dt = lt_new - lt
    dp = (ln_new - ln) * n + dt
    return p_a - dp, p_b + dp, ln_new, lt_new, max(abs(ln_new - ln), norm(dt))
end

# Two fields: one update is the exact solution (the tangential impulse leaves the normal
# velocity unchanged). No iteration, no state.
@inline function _solve_pairs(pairs::NTuple{1, ContactPair{T}}, w::NTuple{2, T}, p::NTuple{2, SVector{3, T}}, tol, max_iter) where {T}
    p1, p2, ln, lt, _ = _update_pair(pairs[1], w[1], w[2], p[1], p[2], zero(T), zero(p[1]))
    return (p1, p2), (ln,), (lt,)
end

# Three fields: the sweep over the pairs (1, 2), (1, 3), (2, 3) written out, so the state
# stays in registers.
@inline function _solve_pairs(pairs::NTuple{3, ContactPair{T}}, w::NTuple{3, T}, p::NTuple{3, SVector{3, T}}, tol, max_iter) where {T}
    p1, p2, p3 = p
    l12 = l13 = l23 = zero(T)
    t12 = t13 = t23 = zero(p1)
    for _ in 1:max_iter
        p1, p2, l12, t12, d12 = _update_pair(pairs[1], w[1], w[2], p1, p2, l12, t12)
        p1, p3, l13, t13, d13 = _update_pair(pairs[2], w[1], w[3], p1, p3, l13, t13)
        p2, p3, l23, t23, d23 = _update_pair(pairs[3], w[2], w[3], p2, p3, l23, t23)
        max(d12, d13, d23) <= tol && break
    end
    return (p1, p2, p3), (l12, l13, l23), (t12, t13, t23)
end

# Any N: a plain loop over the pair index with SVector state (runtime indices into small
# static vectors): one loop body for any N. A fully unrolled sweep compiles in O(pairs²)
# and took about a minute for 6 fields. On a GPU this state lives in slow thread-local
# memory, but nodes with four or more fields are rare (own work list, contact_nodes.jl).
@inline function _solve_pairs(pairs::NTuple{NP, ContactPair{T}}, w::NTuple{N, T}, p::NTuple{N, SVector{3, T}}, tol, max_iter) where {NP, N, T}
    index = _field_pairs(Val(N))
    pv = SVector{N, SVector{3, T}}(p)
    λn = zero(SVector{NP, T})
    λt = SVector{NP, SVector{3, T}}(ntuple(_ -> zero(SVector{3, T}), Val(NP)))
    for _ in 1:max_iter
        dmax = zero(T)
        for q in 1:NP
            pair = pairs[q]
            pair.active || continue
            a, b = index[q]
            p_a, p_b, ln, lt, d = _update_pair(pair, w[a], w[b], pv[a], pv[b], λn[q], λt[q])
            pv   = setindex(setindex(pv, p_a, a), p_b, b)
            λn   = setindex(λn, ln, q)
            λt   = setindex(λt, lt, q)
            dmax = max(dmax, d)
        end
        dmax <= tol && break
    end
    return Tuple(pv), Tuple(λn), Tuple(λt)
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

# Contact force: only the friction work of SLIDING pairs, after Nairn, Bardenhagen &
# Smith (2018), Comput. Part. Mech. 5, 285-296, Eqs. 27, 33-36:
#
#   sliding    |λ_t| at the Coulomb limit μ λ_n; sticking pairs give no heat (their
#              final slip is zero; λ_t then mostly is the reaction to the kick, which
#              is no dissipation)
#   J          = |λ_t|, friction impulse of the step, direction t = λ_t / J (the slip of a
#              relative to b)
#   s_f, s_s   slip speed along t at the end of the step and before the kick
#              (v_rel = v_a - v_b; the state before the kick is the start of the step)
#   W          = J ½ (s_s + s_f)            sliding during the whole step (s_s > 0)
#              = J s_f² / (2 (s_f - s_s))   sliding starts within the step (s_s ≤ 0)
#
# Every term is ≥ 0. The earlier W = λ_t · ½ (v_before + v_final) also counted sticking
# pairs, where λ_t contains the reaction m_red Δv_kick: the cross term with the slip
# before the kick has either sign and created energy at nodes with a small field mass.
@inline function _friction_work(pairs::NTuple{NP, ContactPair{T}}, λn, λt, w::NTuple{N, T}, p0, p1) where {NP, N, T}
    tol = one(T) - sqrt(eps(T))
    v0, v1 = map(*, w, p0), map(*, w, p1)
    work = map(pairs, λn, λt, _pair_first(v0), _pair_second(v0), _pair_first(v1), _pair_second(v1)) do pair, ln, lt, v0_a, v0_b, v1_a, v1_b
        pair.active || return zero(T)
        J = norm(lt)
        (J > zero(T)) & (J >= tol * pair.μ * ln) || return zero(T)    # sticking or no friction
        t   = lt / J
        s_f = dot(v1_a - v1_b, t)
        s_s = dot(v0_a - v0_b, t)
        s_f > zero(T) || return zero(T)
        s_s > zero(T) ? J * T(0.5) * (s_s + s_f) : J * s_f^2 / (2 * (s_f - s_s))
    end
    return sum(work)
end
