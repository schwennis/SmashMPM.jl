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
#   step!:  g2p2g! -> mixing_loss! -> external forces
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
#   contact_node(C, m, p, g, stage)  node update, device function
#     m::NTuple{N, T}                masses of the N fields at the node
#     p::NTuple{N, SVector{3, T}}    momenta
#     g::NTuple{N, SVector{3, T}}    mass gradients (outwards at the surface)
#     stage                          BeforeKick() or AfterKick()
#     -> (p_new, heat)               new momenta, heat per field (BeforeKick: the
#                                    kinetic energy lost, AfterKick: the friction work)
#
# Algorithms: BardenhagenContact (src/contact/bardenhagen.jl), FractureContact
# (PGS pair impulses, src/contact/fracture.jl; with a per-particle field choice
# for cracks and dust, src/contact/fracture_fields.jl).
#
# The node functions below load the node data of all fields, call contact_node
# only at nodes with at least two massive fields and store the result. A new
# contact law therefore only implements contact_node; it does not depend on the
# grid type. With heating, `heat` is added to e_mix of the field: the next G2P
# books it as internal energy of the particles there (like the P2G mixing loss,
# see the section "Heat bookkeeping" in src/transfer.jl).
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
lets the bodies pass through each other.
"""
apply_contact!(::NoContact, ::AbstractGrid, transfer, stage) = nothing
apply_contact!(::NoContact, ::MultiFieldGrid, transfer, stage) = nothing
apply_contact!(contact::AbstractContact, grid::AbstractGrid, transfer, stage) =
    error("$(nameof(typeof(contact))) needs a MultiFieldGrid (one field per body), got a $(nameof(typeof(grid)))")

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
#   ParticleMassGradient()  ∇m_I = Σ_p m_p ∇N_I(x_p), scattered by the P2G
#                           (as in Bardenhagen et al. 2000). Slightly sharper at
#                           edges, but 3 more atomic adds per particle and node in
#                           every P2G (~1/3 more P2G work) and 3 arrays per field.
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

"""True if the P2G has to scatter the mass gradient (MultiFieldGrid with gradient buffers)."""
needs_mass_gradient(contact::AbstractContact) = contact_normals(contact) isa ParticleMassGradient

function _check_normals(contact::AbstractContact, grid::MultiFieldGrid)
    needs_mass_gradient(contact) && isnothing(grid.mass_gradient) &&
        error("$(nameof(typeof(contact))) uses ParticleMassGradient normals, but the MultiFieldGrid " *
              "has no mass gradient buffers (build it with mass_gradient = true)")
    return nothing
end

# --- node gradients: DenseGrid ----------------------------------------------- #
@inline _dense_mass(m, i, j, k) = checkbounds(Bool, m, i, j, k) ? m[i, j, k] : zero(eltype(m))

@inline _dense_gradients(::ParticleMassGradient, grads, states, i, j, k, inv_dx) =
    map(a -> a[i, j, k], grads)
@inline _dense_gradients(::SplineMassGradient, grads, states, i, j, k, inv_dx) =
    map(s -> _spline_gradient((a, b, c) -> _dense_mass(s.mass, a, b, c), i, j, k, inv_dx), states)

# --- node gradients: SparseGrid ---------------------------------------------- #
@inline function _sparse_gradients(::ParticleMassGradient, grads, states, maps, domain, l, tiles, ijk, inv_dx::T) where {T}
    z = zero(SVector{3, T})
    return map((a, tf) -> tf != 0 ? a[l, tf] : z, grads, tiles)
end

# 3x3x3 neighbourhood: at most 8 tiles, looked up once with the stencil cache
# (only at contact nodes, where at least two fields carry mass)
@inline function _sparse_spline_gradient(s, map, domain, tf, i, j, k, inv_dx::T) where {T}
    tf == 0 && return zero(SVector{3, T})       # field not present at this node
    st = find_stencil_tiles(map, (i, j, k), -1, 1)
    function mass(a, b, c)
        node_in_domain(domain, a, b, c) || return zero(T)
        t = node_tile(st, a, b, c)
        return t == 0 ? zero(T) : s.mass[local_index(a, b, c), t]
    end
    return _spline_gradient(mass, i, j, k, inv_dx)
end
@inline function _sparse_gradients(::SplineMassGradient, grads, states, maps, domain, l, tiles, (i, j, k), inv_dx)
    return map((s, mp, tf) -> _sparse_spline_gradient(s, mp, domain, tf, i, j, k, inv_dx), states, maps, tiles)
end


# ---------------------------------------------------------------------------- #
#                            Node update (all grids)                           #
# ---------------------------------------------------------------------------- #
@inline _n_massive(m::NTuple{N, T}) where {N, T} = sum(map(x -> Int(x > sqrt(floatmin(T))), m))

"""
    contact_update!(contact, stage, transfer, states, idxs, present, gradients)

Contact at one node. `states` are the write states of all fields, `idxs[f]` the
index of the node in field f and `present[f]` whether the node exists there
(SparseGrid: tile active). `gradients()` returns the mass gradients of all
fields; it is only called at nodes with at least two massive fields.
Every node is handled by exactly one thread, so no atomics are needed.
"""
@inline function contact_update!(contact, stage, transfer, states, idxs, present, gradients::F) where {F}
    T = eltype(first(states).mass)
    z = zero(SVector{3, T})

    m = map((s, I, ok) -> ok ? s.mass[I...] : zero(T), states, idxs, present)
    _n_massive(m) >= 2 || return nothing        # only one body at the node: nothing to do

    p = map((s, I, ok) -> ok ? s.momentum[I...] : z, states, idxs, present)
    p_new, heat = contact_node(contact, m, p, gradients(), _node_stage(stage, states, idxs, present, p, T))

    heating = transfer_heating(transfer)
    foreach(states, idxs, present, p_new, heat) do s, I, ok, pn, h
        if ok
            s.momentum.x[I...] = pn[1]
            s.momentum.y[I...] = pn[2]
            s.momentum.z[I...] = pn[3]
            heating && (s.e_mix[I...] += h)
        end
    end
    return nothing
end


# ---------------------------------------------------------------------------- #
#                                  DenseGrid                                   #
# ---------------------------------------------------------------------------- #
# One thread per node, all fields have the same node layout.
@inline function dense_contact_node!(contact, stage, transfer, states, grads, i, j, k, inv_dx)
    idxs    = map(_ -> (i, j, k), states)
    present = map(_ -> true, states)
    normals = contact_normals(contact)
    gradients() = _dense_gradients(normals, grads, states, i, j, k, inv_dx)
    contact_update!(contact, stage, transfer, states, idxs, present, gradients)
    return nothing
end

@kernel function dense_contact_kernel!(contact, stage, transfer, states, grads, inv_dx)
    i, j, k = @index(Global, NTuple)
    dense_contact_node!(contact, stage, transfer, states, grads, i, j, k, inv_dx)
end

"""
    node_contact!(contact, grid::MultiFieldGrid, transfer, stage)

Node contact over all fields (calls `contact_node` at every node with at least
two massive fields). The default of `apply_contact!` on a MultiFieldGrid.
"""
apply_contact!(contact::AbstractContact, grid::MultiFieldGrid, transfer, stage) =
    node_contact!(contact, grid, transfer, stage)

function node_contact!(contact::AbstractContact, grid::MultiFieldGrid{T, N, <:DenseGrid}, transfer, stage) where {T, N}
    _check_normals(contact, grid)
    states  = map(f -> f.state_write, grid.fields)
    backend = KernelAbstractions.get_backend(first(states).mass)
    dense_contact_kernel!(backend)(contact, stage, transfer, states, grid.mass_gradient, grid.inv_dx;
                                   ndrange = size(first(states).mass))
    KernelAbstractions.synchronize(backend)
    return nothing
end


# ---------------------------------------------------------------------------- #
#                                  SparseGrid                                  #
# ---------------------------------------------------------------------------- #
# Every field has its own tiles. Launch `own` runs over the active write tiles
# of field `own` and handles a tile only if no field with a lower index has it
# (each node exactly once, launches never touch the same node). The other fields
# are looked up by the tile key. The last field never owns a tile shared with
# another field: N - 1 launches.
#
# Possible optimization: the N - 1 hash lookups are the same for all
# TILE_VOLUME threads of a tile (one workgroup per tile / precomputed list of
# shared tiles). Contact zones are small, so this is not the bottleneck yet.
@inline function sparse_contact_node!(contact, stage, transfer, states, grads, maps, domain, keys_own, own, l, t, inv_dx)
    key   = keys_own[t]
    tiles = map((mp, f) -> f == own ? t : find_tile(mp, key), maps, tuple_indices(maps))
    # owner = first field that has this tile
    owner = minimum(map((tf, f) -> tf != 0 ? f : typemax(Int), tiles, tuple_indices(maps)))
    owner == own || return nothing

    idxs    = map(tf -> (l, tf), tiles)
    present = map(tf -> tf != 0, tiles)
    normals = contact_normals(contact)
    gradients() = _sparse_gradients(normals, grads, states, maps, domain, l, tiles, node_index(key, l), inv_dx)
    contact_update!(contact, stage, transfer, states, idxs, present, gradients)
    return nothing
end

@kernel function sparse_contact_kernel!(contact, stage, transfer, states, grads, maps, domain, keys_own, own, inv_dx)
    l, t = @index(Global, NTuple)
    sparse_contact_node!(contact, stage, transfer, states, grads, maps, domain, keys_own, own, l, t, inv_dx)
end

function node_contact!(contact::AbstractContact, grid::MultiFieldGrid{T, N, <:SparseGrid}, transfer, stage) where {T, N}
    _check_normals(contact, grid)
    states  = map(f -> f.state_write, grid.fields)
    maps    = map(f -> f.map_write, grid.fields)
    domain  = first(grid.fields).domain
    backend = KernelAbstractions.get_backend(first(states).mass)
    kernel  = sparse_contact_kernel!(backend)
    for own in 1:N-1
        n = grid.fields[own].n_active_write
        n == 0 && continue
        kernel(contact, stage, transfer, states, grid.mass_gradient, maps, domain, maps[own].tile_keys, own, grid.inv_dx;
               ndrange = (TILE_VOLUME, n))
    end
    KernelAbstractions.synchronize(backend)
    return nothing
end


# ---------------------------------------------------------------------------- #
#                                  Algorithms                                  #
# ---------------------------------------------------------------------------- #
include("contact/bardenhagen.jl")
include("contact/fracture.jl")
include("contact/fracture_fields.jl")