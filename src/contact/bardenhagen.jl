# ---------------------------------------------------------------------------- #
#                       Bardenhagen contact (Coulomb friction)                 #
# ---------------------------------------------------------------------------- #
# Bardenhagen, Brackbill & Sulsky (2000), "The material-point method for
# granular materials", CMAME 187, 529-541.
#
# At a node with several massive fields b (masses m_b, momenta p_b):
#
#   v_cm = Σ p_b / Σ m_b              center of mass velocity (= single-field result)
#   Δv_b = p_b / m_b - v_cm           velocity of body b relative to the rest
#   n_b  = ∇m_b - Σ_{c≠b} ∇m_c        outward normal of b against the rest of the
#        = 2 ∇m_b - Σ_c ∇m_c          node (normalized; sums over the massive fields).
#                                     For two bodies n_1 = -n_2 exactly, so the
#                                     corrections cancel pairwise.
#   δ_b  = Δv_b · n_b                 approach velocity
#
# Contact only if δ_b > 0 (approaching). Separation and pure sliding are free.
# Then, with the tangential slip Δv_t = Δv_b - δ_b n_b,
#
#   stick (|Δv_t| ≤ μ δ_b):  v_b ← v_cm                       (single-field velocity)
#   slip:                    v_b ← v_b - δ_b n_b - μ δ_b Δv_t / |Δv_t|
#
# i.e. the normal approach is removed and Coulomb friction reduces the slip by
# at most μ δ_b. μ = 0: frictionless; μ = Inf: no slip (but free separation).
#
# Conservation: the corrections act at the same node with equal and opposite
# impulses (two bodies), so the grid momentum and angular momentum are exactly
# unchanged. At nodes with three or more bodies the normals are not collinear;
# the remaining net impulse (exactly 0 for two bodies, up to rounding) is shared
# by mass, which keeps momentum exact there too.
#
# Energy: v_cm is unchanged, so the kinetic energy lost at the node is
#   Σ_b ½ m_b (|Δv_b|² - |Δv_b'|²) ≥ 0      (inelastic normal impact + friction)
# Per field it is returned as `heat`; with heating = true it ends up in the
# internal energy of the particles of that field (relative velocities only:
# accurate in Float32 at high speed).
#
# Known limitations of the plain algorithm (later extensions):
#   - contact is detected as soon as the stencils overlap, i.e. up to ~1-2 cells
#     before the surfaces touch (gap / displacement check, e.g. Nairn 2013)
#   - normals from the mass gradient: the denser body dominates (volume gradient
#     or the normal of the larger body as alternatives, see AbstractNormals)
#   - one μ for all pairs of fields (a μ matrix per pair of fields)
# ---------------------------------------------------------------------------- #
"""
    BardenhagenContact(; μ = 0.0, normals = SplineMassGradient())

Multi-velocity field contact after Bardenhagen et al. (2000) with Coulomb
friction coefficient `μ ≥ 0` (`0`: frictionless, `Inf`: no slip). Every body
gets its own velocity field (MultiFieldGrid); bodies that approach each other
at a node get their normal relative velocity removed, separating bodies are free.
The kinetic energy lost at the contact is booked as heat with `heating = true`.

`normals` selects the mass gradient for the surface normals:
`SplineMassGradient()` (default, gradient of the B-spline interpolant of the
nodal masses, no extra cost in the P2G) or `ParticleMassGradient()` (P2G of
Σ m_p ∇N_I as in the paper, about 1/3 more P2G work).

```julia
setup = SimulationSetup(dx = 0.1, t_max = 1.0, contact = BardenhagenContact(μ = 0.3))
```
"""
struct BardenhagenContact{T, NS <: AbstractNormals} <: AbstractContact
    μ::T
    normals::NS
    function BardenhagenContact{T, NS}(μ, normals) where {T, NS}
        μ >= 0 || throw(ArgumentError("BardenhagenContact: the friction coefficient must be ≥ 0, got μ = $μ"))
        return new{T, NS}(μ, normals)
    end
end
BardenhagenContact(μ::T, normals::NS = SplineMassGradient()) where {T <: Real, NS <: AbstractNormals} =
    BardenhagenContact{T, NS}(μ, normals)
BardenhagenContact(; μ::Real = 0.0, normals::AbstractNormals = SplineMassGradient()) = BardenhagenContact(μ, normals)

contact_normals(c::BardenhagenContact) = c.normals


@inline function contact_node(c::BardenhagenContact, m::NTuple{N, T},
                              p::NTuple{N, SVector{3, T}}, g::NTuple{N, SVector{3, T}},
                              stage::Union{BeforeKick, AfterKickNode}) where {N, T}
    cut   = sqrt(floatmin(T))
    μ     = T(c.μ)                  # simulation precision (μ may be given as Float64)
    M     = sum(m)
    v_cm  = sum(p) / M
    g_sum = sum(map((m_b, g_b) -> m_b > cut ? g_b : zero(g_b), m, g))   # massive fields only

    # velocity change of every field (zero if not in contact) and its friction work
    corr = map(m, p, g) do m_b, p_b, g_b
        _bardenhagen_dv(m_b, p_b, g_b, g_sum, v_cm, μ, cut)
    end
    dp = map((m_b, cr) -> m_b * cr[1], m, corr)
    # net impulse (two fields: 0 up to rounding), shared by mass
    R  = sum(dp)
    p_new = map((m_b, p_b, dp_b) -> p_b + dp_b - (m_b / M) * R, m, p, dp)

    # kinetic energy lost per field by this correction, relative to the (unchanged) v_cm
    loss = map(m, p, p_new) do m_b, p_b, pn_b
        m_b > cut || return zero(T)
        a = p_b  / m_b - v_cm
        b = pn_b / m_b - v_cm
        T(0.5) * m_b * (dot(a, a) - dot(b, b))
    end

    heat = if stage isa AfterKickNode
        # contact force: only the friction work of the sliding fields (Nairn et al. 2018,
        # see _friction_work), at most the kinetic energy that the correction removes at
        # this node (safety bound: the contact never books more heat than it removes)
        W = min(_friction_work(m, corr, stage.p_before, p_new, cut), max(sum(loss), zero(T)))
        map(m_b -> W * (m_b / M), m)
    else
        # impact: the kinetic energy lost per field
        loss
    end
    return p_new, heat
end

# Friction work of the sliding fields after Nairn, Bardenhagen & Smith (2018),
# Comput. Part. Mech. 5, 285-296, Eqs. 27, 33-36, per field b against the rest of
# the node (slip relative to the centre of mass velocity of the node):
#
#   sliding    Coulomb limit reached (_bardenhagen_dv); sticking fields give no heat
#              (final slip zero; their impulse is mostly the reaction to the kick)
#   J          = |J_t,b|, tangential friction impulse, direction t = slip of b
#   s_f, s_s   slip speed along t at the end of the step and before the kick, relative
#              to the centre of mass velocity of the respective state
#   W_b        = J ½ (s_s + s_f)            sliding during the whole step (s_s > 0)
#              = J s_f² / (2 (s_f - s_s))   sliding starts within the step (s_s ≤ 0)
#
# For two fields Σ_b W_b = J × relative slip (the centre of mass terms cancel). Every
# term is ≥ 0. The earlier W = -Σ_b J_t,b · ½ (v_before + v_final) also counted sticking
# fields, whose impulse contains the reaction to the kick: the cross term with the slip
# before the kick has either sign and created energy at nodes with a small field mass.
@inline function _friction_work(m::NTuple{N, T}, corr, p_before, p_new, cut) where {N, T}
    M  = sum(m)
    v0 = sum(p_before) / M                  # centre of mass velocity before the kick
    v1 = sum(p_new) / M                     # and at the end of the step
    w = map(m, corr, p_before, p_new) do m_b, cr, pb, pn
        ((m_b > cut) & cr[3]) || return zero(T)
        dv, n = cr[1], cr[2]
        Jt = m_b * (dv - dot(dv, n) * n)    # tangential impulse, against the slip of b
        J  = norm(Jt)
        J > zero(T) || return zero(T)
        t   = -Jt / J
        s_f = dot(pn / m_b - v1, t)
        s_s = dot(pb / m_b - v0, t)
        s_f > zero(T) || return zero(T)
        s_s > zero(T) ? J * T(0.5) * (s_s + s_f) : J * s_f^2 / (2 * (s_f - s_s))
    end
    return sum(w)
end

"""
Velocity correction of one field (Bardenhagen, Coulomb friction), zero if not in
contact, the normal n_b used (zero if not in contact) and whether the field slides
(Coulomb limit reached; only then the friction work is heat).
"""
@inline function _bardenhagen_dv(m_b::T, p_b, g_b, g_sum, v_cm, μ::T, cut::T) where {T}
    z = (zero(SVector{3, T}), zero(SVector{3, T}), false)
    m_b > cut || return z

    n  = 2 * g_b - g_sum                    # body b against the rest of the node
    nn = norm(n)
    nn > cut || return z                    # no direction (e.g. symmetric overlap)
    n  = n / nn

    Δv = p_b / m_b - v_cm
    δ  = dot(Δv, n)                         # approach velocity along the outward normal
    δ > 0 || return z                       # separating or sliding: free

    vt  = Δv - δ * n                        # tangential slip
    vtn = norm(vt)
    vtn <= μ * δ && return -Δv, n, false                # stick: move with the center of mass
    return -(δ * n + (μ * δ / vtn) * vt), n, true       # slip: no approach, friction μ δ against the slip
end