# ---------------------------------------------------------------------------- #
#                                    Contact                                   #
# ---------------------------------------------------------------------------- #
# Without a contact algorithm (NoContact, default) all particle sets share one
# grid: at shared nodes the bodies get one common velocity, i.e. they stick
# together (no slip, no separation) as soon as their stencils overlap.
#
# A contact algorithm works on a MultiFieldGrid (src/grids/multi_field_grid.jl,
# one velocity field per body) and couples the fields node by node, twice per
# step (Bardenhagen et al. 2000):
#
#   step!:  g2p2g! -> mixing_loss! -> external forces -> prepare_contact!
#           -> apply_contact!(BeforeKick) -> grid_kick! -> apply_contact!(AfterKick)
#           -> boundary conditions -> grid_reset!
#
#   BeforeKick  on the momentum of the P2G: removes the approach of the bodies
#               (the impact); the kinetic energy lost there is heat
#   AfterKick   on the kicked momentum: the contact force that keeps the
#               internal forces of the step from pushing the fields into each
#               other. Every field sees a free surface at the contact, so its
#               stress accelerates the edge nodes (small mass) towards the other
#               body; removing that velocity is the reaction force, not
#               dissipation. Only the friction work of SLIDING contacts is heat
#               here (Nairn, Bardenhagen & Smith 2018): friction impulse times the
#               slip speed of the step, from the state before the kick
#               (p - dt_kick f, after the first correction) to the final state.
#               Sticking contacts give no heat: their impulse is mostly the
#               reaction to the kick. The heat is bounded by the kinetic energy the
#               correction removes at the node.
#
# With a single correction after the kick, the removed edge velocities were booked
# as heat every step while the compression energy stayed in the material: the
# energy budget grew by tens of percent per µs in a stiff impact.
#
# Interface of a contact algorithm C <: AbstractContact:
#   needs_fields(C) -> Bool          true: build_mpm_model builds a MultiFieldGrid
#   contact_normals(C)               where the mass gradients come from (see below)
#   takes_part(C, m_f, M) -> Bool    does a field of mass m_f take part at a node of
#                                    mass M? (default: it has mass)
#   contact_node(C, m, p, g, stage, ids)  node update, device function
#     m::NTuple{K, T}                masses of the K fields at the node
#     p::NTuple{K, SVector{3, T}}    momenta
#     g::NTuple{K, SVector{3, T}}    mass gradients (outwards at the surface)
#     stage                          BeforeKick() or AfterKick()
#     ids::NTuple{K, Int}            which fields of the grid these are; a law that does
#                                    not need them implements the method without `ids`
#     -> (p_new, heat)               new momenta, heat per field (BeforeKick: the
#                                    kinetic energy lost, AfterKick: the friction work)
#
# Algorithms: BardenhagenContact (src/contact/bardenhagen.jl), FractureContact
# (PGS pair impulses, src/contact/fracture.jl; with a per-particle field choice
# for cracks and dust, src/contact/fracture_fields.jl).
#
# The node kernels (src/contact/contact_nodes.jl) run over lists of the nodes where at
# least two fields take part, load the data of these fields, call contact_node and
# store the result. K is 2 or 3 (compiled for exactly that many fields), or the
# number of all fields N with zeros for the ones not taking part. A new contact law
# therefore only implements contact_node; it does not depend on the grid type. With
# heating, `heat` is added to e_mix of the field: the next G2P books it as internal
# energy of the particles there (like the P2G mixing loss, see the section "Heat
# bookkeeping" in src/transfer.jl).
# ---------------------------------------------------------------------------- #
abstract type AbstractContact end

"""
    NoContact()

No contact algorithm (default): all bodies share one grid and stick together
where their stencils overlap.
"""
struct NoContact <: AbstractContact end

"""True if the contact algorithm needs one velocity field per body (MultiFieldGrid)."""
needs_fields(::AbstractContact) = true
needs_fields(::NoContact) = false

"""Stage of the contact correction (see the header of src/contact.jl)."""
abstract type ContactStage end
"""Correction of the P2G momentum: the impact, its kinetic energy loss is heat."""
struct BeforeKick <: ContactStage end
"""
    AfterKick(dt_kick)

Correction of the kicked momentum: the contact force, only its friction work is
heat. `dt_kick` is the time step of the kick (p_before = p - dt_kick f).
"""
struct AfterKick{T} <: ContactStage
    dt_kick::T
end
AfterKick() = AfterKick(false)              # no kick information: the kicked state is the reference

# node data of AfterKick: the momenta before the kick
struct AfterKickNode{P} <: ContactStage
    p_before::P
end
@inline _node_stage(s::BeforeKick, states, idxs, present, p, ::Type{T}) where {T} = s
@inline function _node_stage(s::AfterKick, states, idxs, present, p, ::Type{T}) where {T}
    dt = T(s.dt_kick)
    return AfterKickNode(map((st, I, ok, pf) -> ok ? pf - dt * st.force[I...] : pf, states, idxs, present, p))
end

"""
    apply_contact!(contact, grid, transfer, stage)

Contact correction of the write state of `grid` at `stage` (`BeforeKick()` /
`AfterKick()`). Does nothing for `NoContact`; a MultiFieldGrid without contact
lets the bodies pass through each other. Needs `prepare_contact!` after every P2G.
"""
apply_contact!(::NoContact, ::AbstractGrid, transfer, stage) = nothing
apply_contact!(::NoContact, ::MultiFieldGrid, transfer, stage) = nothing
apply_contact!(contact::AbstractContact, grid::AbstractGrid, transfer, stage) =
    error("$(nameof(typeof(contact))) needs a MultiFieldGrid (one field per body), got a $(nameof(typeof(grid)))")

"""
    prepare_contact!(contact, grid, particle_sets, spline)

Once per step, after the P2G: find the contact nodes of the write state and, for
`ParticleMassGradient` normals, scatter the mass gradient there. Both stages of
`apply_contact!` use the result. Does nothing for `NoContact` / a grid with one field.
"""
prepare_contact!(::NoContact, ::AbstractGrid, particle_sets, spline) = nothing
prepare_contact!(::NoContact, ::MultiFieldGrid, particle_sets, spline) = nothing
prepare_contact!(contact::AbstractContact, grid::AbstractGrid, particle_sets, spline) = nothing     # error in apply_contact!
prepare_contact!(contact::AbstractContact, grid::MultiFieldGrid, particle_sets, spline) =
    prepare_contact_nodes!(contact, grid, particle_sets, spline)

function prepare_contact_nodes!(contact::AbstractContact, grid::MultiFieldGrid{T, N}, particle_sets, spline) where {T, N}
    _check_normals(contact, grid)
    if N > 1
        list_contact_nodes!(contact, grid)
        needs_mass_gradient(contact) && scatter_mass_gradient!(grid, particle_sets, spline)
    end
    grid.contact_nodes.ready = true
    return nothing
end

"""Does a field of mass `m_f` take part in the contact at a node of total mass `M`?"""
@inline takes_part(::AbstractContact, m_f::T, M::T) where {T} = m_f > sqrt(floatmin(T))

# laws that do not need to know which fields these are
@inline contact_node(contact::AbstractContact, m, p, g, stage, ids) = contact_node(contact, m, p, g, stage)
contact_node(contact::AbstractContact, m, p, g, stage) = _not_implemented(:contact_node, contact)
"""Node law at the first stage (impact), e.g. for tests."""
contact_node(contact::AbstractContact, m, p, g) = contact_node(contact, m, p, g, BeforeKick())
# without the momenta before the kick (direct calls): the kicked state is the reference
contact_node(contact::AbstractContact, m, p, g, ::AfterKick) = contact_node(contact, m, p, g, AfterKickNode(p))


# ---------------------------------------------------------------------------- #
#                         Surface normals (mass gradient)                      #
# ---------------------------------------------------------------------------- #
# The normal of body b at a node follows from the mass gradient of its field.
# Both schemes give ∇m pointing outwards (from the body to the node), in kg/m:
#
#   SplineMassGradient()    (default) gradient of the B-spline interpolant of the
#                           nodal masses at the node, ∇m(x_I) = -Σ_J m_J ∇N_J(x_I)
#                           (outwards: minus). For the quadratic spline this is the
#                           central difference with a [⅛, ¾, ⅛] smoothing across
#                           (26 neighbours). No P2G cost; only evaluated at contact
#                           nodes. Best normals on curved surfaces.
#   ParticleMassGradient()  ∇m_I = Σ_p m_p ∇N_I(x_p) (as in Bardenhagen et al. 2000).
#                           Slightly sharper at edges; scattered after the P2G by a
#                           separate particle loop, only to the contact nodes
#                           (contact_nodes.jl). 3 arrays per field.
abstract type AbstractNormals end
struct SplineMassGradient   <: AbstractNormals end
struct ParticleMassGradient <: AbstractNormals end

# B-spline gradient of the nodal mass field at node (i, j, k), outwards (minus).
# `mass(a, b, c)` returns the nodal mass of node (a, b, c) (0 outside / inactive).
# Quadratic B-spline at the node offsets o = J - I ∈ {-1, 0, 1}:
#   N  = (⅛, ¾, ⅛),   dN/dx = -o/(2Δx)  (N'(ξ) at ξ = -o)
@inline function _spline_gradient(mass::F, i, j, k, inv_dx::T) where {F, T}
    w(o) = o == 0 ? T(0.75) : T(0.125)
    gx = gy = gz = zero(T)
    for c in -1:1, b in -1:1, a in -1:1
        (a == 0) & (b == 0) & (c == 0) && continue     # the node itself has ∇N = 0
        m  = mass(i + a, j + b, k + c)
        gx += a * w(b) * w(c) * m
        gy += b * w(a) * w(c) * m
        gz += c * w(a) * w(b) * m
    end
    return -(T(0.5) * inv_dx) * SVector{3, T}(gx, gy, gz)
end

"""Where the contact takes its mass gradients from (`SplineMassGradient()` / `ParticleMassGradient()`)."""
contact_normals(::AbstractContact) = SplineMassGradient()

"""True if the contact scatters the mass gradient of the particles (MultiFieldGrid with gradient buffers)."""
needs_mass_gradient(contact::AbstractContact) = contact_normals(contact) isa ParticleMassGradient

function _check_normals(contact::AbstractContact, grid::MultiFieldGrid)
    needs_mass_gradient(contact) && isnothing(grid.mass_gradient) &&
        error("$(nameof(typeof(contact))) uses ParticleMassGradient normals, but the MultiFieldGrid " *
              "has no mass gradient buffers (build it with mass_gradient = true)")
    return nothing
end

# --- nodal masses for the spline gradient: DenseGrid ------------------------- #
@inline _dense_mass(m, i, j, k) = checkbounds(Bool, m, i, j, k) ? m[i, j, k] : zero(eltype(m))

# --- node gradients: SparseGrid ---------------------------------------------- #
# 3x3x3 neighbourhood: at most 8 tiles, looked up once with the stencil cache
# (only at contact nodes, where at least two fields carry mass)
@inline function _sparse_spline_gradient(s, map, nodes, i, j, k, inv_dx::T) where {T}
    st = find_stencil_tiles(map, (i, j, k), -1, 1)
    function mass(a, b, c)
        in_box(nodes, a, b, c) || return zero(T)
        t = node_tile(st, a, b, c)
        return t == 0 ? zero(T) : s.mass[local_index(a, b, c), t]
    end
    return _spline_gradient(mass, i, j, k, inv_dx)
end


# ---------------------------------------------------------------------------- #
#                                Contact kernels                               #
# ---------------------------------------------------------------------------- #
apply_contact!(contact::AbstractContact, grid::MultiFieldGrid, transfer, stage) =
    node_contact!(contact, grid, transfer, stage)

# ---------------------------------------------------------------------------- #
#                                  Algorithms                                  #
# ---------------------------------------------------------------------------- #
include("contact/bardenhagen.jl")
include("contact/fracture.jl")
include("contact/fracture_fields.jl")
include("contact/contact_nodes.jl")