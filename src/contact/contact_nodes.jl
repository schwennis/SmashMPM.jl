# ---------------------------------------------------------------------------- #
#        Contact nodes: work lists, mass gradient and node kernels             #
# ---------------------------------------------------------------------------- #
# Only a few percent of the active nodes carry two or more fields. They are
# collected once per step, everything expensive then only runs on them:
#
#   prepare_contact!                         once per step, after the P2G
#     1. shared tiles     tiles that at least two fields have, with the tile index
#                         of every field (the only hash lookups of the contact)
#     2. contact nodes    nodes of the shared tiles with ≥ 2 fields taking part
#                         (`takes_part`), sorted by their number into work lists
#     3. mass gradient    only for ParticleMassGradient: ∇m_I = Σ_p m_p ∇N_I(x_p),
#                         scattered only to the nodes and fields of the lists
#   apply_contact!(BeforeKick / AfterKick)   one launch per work list
#
# Both stages use the same lists: the kick changes the momenta, not the masses.
#
# Work lists (classes): 2 fields, 3 fields, ≥ 4 fields. In the first two only the
# fields taking part are loaded and the node law is compiled for exactly 2 / 3
# fields: a closed solution / a small unrolled solver whose state fits into the
# registers of a GPU thread. Only the last one works on all N fields.
#
# List entry (UInt64):   bits 0..31 node,  then 8 bits per field (up to 3 fields)
#   node = l + TILE_VOLUME (s - 1)   SparseGrid: local node l of shared tile s
#        = linear index              DenseGrid
#
# The mass gradient is a second, light particle loop after the P2G (same positions
# and field masks, so exactly the stencil of the P2G). In the P2G itself it would
# cost 3 atomic adds for every particle and node, although ∇m is only read at
# contact nodes. Here a particle first looks at the contact flags of its tiles
# (one UInt64 per tile, bit l - 1 = node l) and is done if none is set.
# ---------------------------------------------------------------------------- #
@assert TILE_VOLUME <= 64 "the contact flags of a tile are the bits of one UInt64"

"""
Work lists of the contact, one per MultiFieldGrid (see the header of
src/contact/contact_nodes.jl). All buffers grow on demand.
"""
mutable struct ContactNodes{C, L, A, TL, FL}
    lists::NTuple{C, L}         # vectors of UInt64: contact nodes with 2, 3, ≥ 4 fields
    counts::NTuple{C, Int}      # number of entries of every list
    counter::A                  # device counter (Int32) of the lists / shared tiles
    tiles::TL                   # SparseGrid: Int32 (n_fields, capacity), tile of every field in a shared tile
    n_tiles::Int                # number of shared tiles
    flags::FL                   # contact flags of every field (only with a mass gradient buffer), else nothing
    ready::Bool                 # prepare_contact! has run for the current write state
end

function ContactNodes(fields::NTuple{N, AbstractGrid}, with_gradient::Bool) where {N}
    backend = KernelAbstractions.get_backend(first(fields).state_write.mass)
    lists   = ntuple(_ -> KernelAbstractions.allocate(backend, UInt64, 1024), Val(clamp(N - 1, 1, 3)))
    counter = _to_backend(backend, zeros(Int32, length(lists)))
    flags   = with_gradient ? map(_allocate_flags, fields) : nothing
    return ContactNodes(lists, map(_ -> 0, lists), counter, _allocate_shared_tiles(first(fields), N, 64), 0, flags, false)
end

_allocate_shared_tiles(::DenseGrid, n_fields, n) = nothing
_allocate_shared_tiles(g::SparseGrid, n_fields, n) =
    KernelAbstractions.allocate(KernelAbstractions.get_backend(g.state_write.mass), Int32, n_fields, n)

_allocate_flags(g::DenseGrid) =
    _to_backend(KernelAbstractions.get_backend(g.state_write.mass), fill(false, size(g.state_write.mass)))
_allocate_flags(g::SparseGrid) =
    _to_backend(KernelAbstractions.get_backend(g.state_write.mass), zeros(UInt64, pool_tiles(g)))

# flags of all nodes off (the write pool may have grown since the last step)
_reset_flags(flags, ::DenseGrid) = (fill!(flags, false); flags)
function _reset_flags(flags, g::SparseGrid)
    length(flags) < pool_tiles(g) && return _allocate_flags(g)
    fill!(view(flags, 1:g.n_active_write), 0)
    return flags
end

"""Room for `n` elements plus headroom (contents are lost)."""
_grown(a::AbstractVector, n) = length(a) >= n ? a : similar(a, n + n ÷ 4)
_grown(a::AbstractMatrix, n) = size(a, 2) >= n ? a : similar(a, size(a, 1), n + n ÷ 4)


# ---- node classes ----------------------------------------------------------- #
"""Nodes where exactly K fields take part; the entry holds their indices."""
struct FewFields{K} end
"""Nodes with more fields than an entry can hold: the node law gets all N fields."""
struct AllFields{N} end

"""Class of every work list for N fields."""
@inline node_classes(::Val{2}) = (FewFields{2}(),)
@inline node_classes(::Val{3}) = (FewFields{2}(), FewFields{3}())
@inline node_classes(::Val{N}) where {N} = (FewFields{2}(), FewFields{3}(), AllFields{N}())

const ENTRY_NODE_BITS  = 32
const ENTRY_FIELD_BITS = 8
@inline _entry_node(e::UInt64) = Int(e & 0xffffffff)
@inline _entry_fields(::FewFields{K}, e::UInt64) where {K} =
    ntuple(q -> Int((e >> (ENTRY_NODE_BITS + ENTRY_FIELD_BITS * (q - 1))) & 0xff), Val(K))
@inline _entry_fields(::AllFields{N}, e::UInt64) where {N} = ntuple(identity, Val(N))

# entry of a node; `bits`: bit f - 1 = field f takes part (the first three are stored)
@inline function _node_entry(node, bits::UInt64)
    b2 = bits & (bits - 1)              # without the lowest set bit
    b3 = b2 & (b2 - 1)
    f(b) = b == 0 ? UInt64(0) : UInt64(trailing_zeros(b) + 1)
    return UInt64(node) | (f(bits) << 32) | (f(b2) << 40) | (f(b3) << 48)
end


# ---- candidate nodes -------------------------------------------------------- #
# Numbering of the nodes that can belong to several fields, common to all of them
# (SparseGrid: the nodes of the shared tiles, DenseGrid: all nodes). field_index gives the
# index of such a node in the arrays of field f.
struct SharedTileNodes{A, M, B}
    tiles::A            # tile of every field in the shared tiles
    maps::M             # tile maps of all fields, only for the spline gradient (else nothing)
    nodes::B            # IndexBox of the existing nodes
end
Adapt.@adapt_structure SharedTileNodes
struct BoxNodes
    dims::NTuple{3, Int}
end

@inline function field_index(loc::SharedTileNodes, node, f)
    s0, l0 = divrem((node - 1) % UInt32, TILE_VOLUME % UInt32)
    return Int(l0) + 1, Int(@inbounds loc.tiles[f, Int(s0) + 1])
end
@inline field_index(loc::BoxNodes, node, f) = @inbounds Tuple(CartesianIndices(loc.dims)[node])

@inline _exists(I::NTuple{2, Int}) = I[2] != 0      # SparseGrid: tile of the field, 0: not active
@inline _exists(::NTuple{3, Int})  = true
"""Value of the node array `a` at index `I` of its field, 0 if the field has no tile there."""
@inline _node_value(a, I) = _exists(I) ? (@inbounds a[I...]) : zero(eltype(a))

# `normals`: SplineMassGradient() also needs the tile maps, to look up the neighbour nodes
node_location(grid::MultiFieldGrid{T, N, <:DenseGrid}, normals = nothing) where {T, N} =
    BoxNodes(size(first(grid.fields).state_write.mass))
node_location(grid::MultiFieldGrid{T, N, <:SparseGrid}, normals = nothing) where {T, N} =
    SharedTileNodes(grid.contact_nodes.tiles, _tile_maps(normals, grid.fields), first(grid.fields).nodes)
_tile_maps(normals, fields)              = nothing
_tile_maps(::SplineMassGradient, fields) = map(f -> f.map_write, fields)
n_nodes(loc::BoxNodes, grid)        = prod(loc.dims)
n_nodes(loc::SharedTileNodes, grid) = TILE_VOLUME * grid.contact_nodes.n_tiles


# ---------------------------------------------------------------------------- #
#                      1. Shared tiles, 2. contact nodes                        #
# ---------------------------------------------------------------------------- #
# Launch `own` runs over the write tiles of field `own`. The lowest field that has
# the tile registers it if there is a second one (each tile once, N - 1 launches).
@kernel function shared_tiles_kernel!(tiles, counter, maps, keys_own, own)
    t = @index(Global, Linear)
    find_shared_tile!(tiles, counter, maps, keys_own, own, t)
end

@inline function find_shared_tile!(tiles, counter, maps, keys_own, own, t)
    key = @inbounds keys_own[t]
    tl  = map((mp, f) -> f == own ? Int32(t) : Int32(find_tile(mp, key)), maps, tuple_indices(maps))
    has = _field_bits(!iszero, tl)
    lower, higher = has & ((UInt64(1) << (own - 1)) - 1), has >> own
    (lower == 0) & (higher != 0) || return nothing
    s = Int(@inbounds Atomix.@atomic counter[1] += Int32(1))
    if s <= size(tiles, 2)
        each_index(f -> (@inbounds tiles[f, s] = tl[f]), tl)
    end
    return nothing
end

"""Bit f - 1 is set if `test(x[f])`."""
@inline _field_bits(test::F, x::Tuple) where {F} =
    reduce(|, map((x_f, f) -> test(x_f) ? UInt64(1) << (f - 1) : UInt64(0), x, tuple_indices(x)))

@kernel function contact_nodes_kernel!(contact, lists, counter, loc, masses, flags, grads)
    node = @index(Global, Linear)
    list_contact_node!(contact, lists, counter, loc, node, masses, flags, grads)
end

@inline function list_contact_node!(contact, lists::Tuple, counter, loc, node, masses, flags, grads)
    idxs = map(f -> field_index(loc, node, f), tuple_indices(masses))
    m    = map(_node_value, masses, idxs)
    M    = sum(m)
    bits = _field_bits(m_f -> takes_part(contact, m_f, M), m)
    n    = count_ones(bits)
    n >= 2 || return nothing

    c    = min(n - 1, length(lists))
    slot = Int(@inbounds Atomix.@atomic counter[c] += Int32(1))
    list = pick(lists, c)
    slot <= length(list) && (@inbounds list[slot] = _node_entry(node, bits))    # full: the host repeats with a larger list
    _flag_contact_node!(flags, grads, bits, idxs)
    return nothing
end

# The gradient buffers are only zeroed where the gradient is needed
@inline _flag_contact_node!(::Nothing, grads, bits, idxs) = nothing
@inline function _flag_contact_node!(flags::Tuple, grads::Tuple, bits, idxs)
    each_index(flags) do f
        if (bits >> (f - 1)) & 1 == 1
            gr, I = grads[f], idxs[f]
            z = zero(eltype(gr.x))
            @inbounds gr.x[I...] = z
            @inbounds gr.y[I...] = z
            @inbounds gr.z[I...] = z
            _set_flag!(flags[f], I)
        end
    end
    return nothing
end
@inline _set_flag!(fl, (l, t)::NTuple{2, Int})    = (@inbounds Atomix.@atomic :monotonic fl[t] |= UInt64(1) << (l - 1); nothing)
@inline _set_flag!(fl, (i, j, k)::NTuple{3, Int}) = (@inbounds fl[i, j, k] = true; nothing)

# ---- host side -------------------------------------------------------------- #
_find_shared_tiles!(cn::ContactNodes, fields::NTuple{N, DenseGrid}) where {N} = nothing
function _find_shared_tiles!(cn::ContactNodes, fields::NTuple{N, SparseGrid}) where {N}
    maps    = map(f -> f.map_write, fields)
    backend = KernelAbstractions.get_backend(cn.counter)
    kernel  = list_kernel(shared_tiles_kernel!, backend)
    while true
        fill!(cn.counter, 0)
        for own in 1:N-1
            n = fields[own].n_active_write
            n > 0 && kernel(cn.tiles, cn.counter, maps, maps[own].tile_keys, own; ndrange = n)
        end
        KernelAbstractions.synchronize(backend)
        cn.n_tiles = Int(Array(cn.counter)[1])
        cn.n_tiles <= size(cn.tiles, 2) && return nothing
        cn.tiles = _grown(cn.tiles, cn.n_tiles)
    end
end

"""
    list_contact_nodes!(contact, grid::MultiFieldGrid)

Fill the work lists (`grid.contact_nodes`) from the masses of the write state.
"""
function list_contact_nodes!(contact, grid::MultiFieldGrid)
    cn      = grid.contact_nodes
    masses  = map(f -> f.state_write.mass, grid.fields)
    backend = KernelAbstractions.get_backend(first(masses))
    isnothing(cn.flags) || (cn.flags = map(_reset_flags, cn.flags, grid.fields))
    _find_shared_tiles!(cn, grid.fields)
    loc     = node_location(grid)
    n       = n_nodes(loc, grid)
    kernel  = list_kernel(contact_nodes_kernel!, backend)
    while true
        fill!(cn.counter, 0)
        n > 0 && kernel(contact, cn.lists, cn.counter, loc, masses, cn.flags, grid.mass_gradient; ndrange = n)
        KernelAbstractions.synchronize(backend)
        counts    = Array(cn.counter)
        cn.counts = ntuple(c -> Int(counts[c]), Val(length(cn.lists)))
        all(map((list, n) -> n <= length(list), cn.lists, cn.counts)) && return nothing
        cn.lists  = map(_grown, cn.lists, cn.counts)
    end
end


# ---------------------------------------------------------------------------- #
#                     3. Mass gradient at the contact nodes                     #
# ---------------------------------------------------------------------------- #
"""One field as the target of the mass gradient: its write access, gradient and contact flags."""
struct GradientTarget{A, G, FL}
    access::A
    grad::G             # StructArray{SVector{3, T}}, layout of the write state
    flags::FL
end
Adapt.@adapt_structure GradientTarget

_gradient_target(grid, f) = GradientTarget(write_access(grid.fields[f]), grid.mass_gradient[f], grid.contact_nodes.flags[f])

@inline _is_contact(flags, (l, t)::NTuple{2, Int})    = ((@inbounds flags[t]) >> (l - 1)) & 1 == 1
@inline _is_contact(flags, (i, j, k)::NTuple{3, Int}) = @inbounds flags[i, j, k]

# does any tile of the stencil contain a contact node? (DenseGrid: not known)
@inline _any_contact(flags, ::Nothing) = true
@inline _any_contact(flags, st::StencilTiles) = reduce(|, map(t -> t == 0 ? UInt64(0) : (@inbounds flags[t]), st.t)) != 0

@inline _particle_mask(::Nothing, p_idx) = UInt64(0)
@inline _particle_mask(masks, p_idx)     = @inbounds masks[p_idx]

"""
Add m_p ∇N_I(x_p) of one particle to the contact nodes of its P2G stencil, with the
APIC gradient ∇N_I = N_I M⁻¹ (x_I - x_p). `targets[s + 1]`: field of mask slot s.
"""
@inline function scatter_gradient_particle!(p_idx, positions, masses, masks, targets::Tuple, origin, inv_dx, spline)
    grid_pos = grid_position((@inbounds positions[p_idx]), inv_dx, origin)
    position_ok(first(targets).access, grid_pos) || return nothing
    base   = get_support_base(spline, grid_pos)
    lo, w  = _stencil_frame(spline, base)
    mask   = _particle_mask(masks, p_idx)
    each_index(targets) do s
        target = targets[s]
        _mask_uses(mask, s - 1, w^3) || return nothing
        cache = stencil_cache(target.access, spline, base)
        _any_contact(target.flags, cache) || return nothing
        _scatter_gradient!(target, cache, mask, s - 1, (@inbounds masses[p_idx]), grid_pos, base, lo, w, inv_dx, spline)
    end
    return nothing
end

@inline function _scatter_gradient!(target, cache, mask, slot, mass, grid_pos, base, lo, w, inv_dx, spline)
    dx      = 1 / inv_dx
    weights = stencil_weights(spline, grid_pos, base)
    iterator_i, iterator_j, iterator_k = get_support_offsets(spline)
    for di in iterator_i, dj in iterator_j, dk in iterator_k
        i, j, k = base[1] + di, base[2] + dj, base[3] + dk
        _mask_slot(mask, _stencil_n(lo, w, i, j, k)) == slot || continue
        I, status = node_slot(target.access, cache, i, j, k)
        (status == NODE_OK && _is_contact(target.flags, I)) || continue
        r_rel  = (SVector(i, j, k) - grid_pos) * dx
        m_grad = (stencil_weight(weights, di, dj, dk) * mass * M_inv(spline, inv_dx)) * r_rel
        atomic_add!(target.grad.x, I, m_grad[1])
        atomic_add!(target.grad.y, I, m_grad[2])
        atomic_add!(target.grad.z, I, m_grad[3])
    end
    return nothing
end

@kernel function mass_gradient_kernel!(positions, masses, masks, targets, origin, inv_dx, spline)
    p_idx = @index(Global, Linear)
    scatter_gradient_particle!(p_idx, positions, masses, masks, targets, origin, inv_dx, spline)
end

"""
    scatter_mass_gradient!(grid::MultiFieldGrid, particle_sets, spline)

∇m_I = Σ_p m_p ∇N_I(x_p) of every field at the contact nodes of the work lists, from
the particle positions and field masks of the last P2G.
"""
function scatter_mass_gradient!(grid::MultiFieldGrid, particle_sets, spline)
    sum(grid.contact_nodes.counts) == 0 && return nothing
    backend = KernelAbstractions.get_backend(first(grid.fields).state_write.mass)
    kernel  = mass_gradient_kernel!(backend)
    foreach(particle_sets, tuple_indices(particle_sets)) do ps, s
        fields, masks = _particle_fields(grid, grid.fracture, s)
        kernel(ps.particles.pos, ps.particles.mass, masks, map(f -> _gradient_target(grid, f), fields),
               grid.origin, grid.inv_dx, spline; ndrange = length(ps.particles))
    end
    KernelAbstractions.synchronize(backend)
    return nothing
end

# fields a particle set writes to and the field masks (FractureContact: fracture_fields.jl)
_particle_fields(grid::MultiFieldGrid, ::Nothing, s) = (grid.set_field[s],), nothing


# ---------------------------------------------------------------------------- #
#                              Contact at one node                             #
# ---------------------------------------------------------------------------- #
# mass gradient of field f at the node with index I in that field
@inline node_gradient(::ParticleMassGradient, loc, grads, s, f, I, inv_dx) = @inbounds pick(grads, f)[I...]
@inline node_gradient(::SplineMassGradient, loc::BoxNodes, grads, s, f, (i, j, k), inv_dx) =
    _spline_gradient((a, b, c) -> _dense_mass(s.mass, a, b, c), i, j, k, inv_dx)
@inline function node_gradient(::SplineMassGradient, loc::SharedTileNodes, grads, s, f, (l, t), inv_dx)
    map = pick(loc.maps, f)
    i, j, k = node_index((@inbounds map.tile_keys[t]), l)
    return _sparse_spline_gradient(s, map, loc.nodes, i, j, k, inv_dx)
end

# which of the loaded fields take part: all of them, or decided again from the masses
@inline _present(::FewFields, contact, m)     = map(Returns(true), m)
@inline _present(::AllFields, contact, m)     = (M = sum(m); map(m_f -> takes_part(contact, m_f, M), m))

"""
    contact_update!(contact, stage, transfer, loc, states, grads, inv_dx, class, entry)

Contact at the node of one list entry: loads the fields taking part, calls
`contact_node` and stores the momenta (and the heat, with heating). Every node is
handled by exactly one thread, so no atomics are needed.
"""
@inline function contact_update!(contact, stage, transfer, loc, states::Tuple, grads, inv_dx::T, class, entry::UInt64) where {T}
    z    = zero(SVector{3, T})
    ids  = _entry_fields(class, entry)
    node = _entry_node(entry)
    st   = map(f -> pick(states, f), ids)
    idxs = map(f -> field_index(loc, node, f), ids)

    m_all   = map((s, I) -> _node_value(s.mass, I), st, idxs)
    present = _present(class, contact, m_all)
    m = map((m_f, ok) -> ok ? m_f : zero(T), m_all, present)
    p = map((s, I, ok) -> ok ? (@inbounds s.momentum[I...]) : z, st, idxs, present)
    g = map((s, f, I, ok) -> ok ? node_gradient(contact_normals(contact), loc, grads, s, f, I, inv_dx) : z,
            st, ids, idxs, present)
    p_new, heat = contact_node(contact, m, p, g, _node_stage(stage, st, idxs, present, p, T), ids)

    heating = transfer_heating(transfer)
    each_index(st) do q
        if present[q]
            s, I, pn = st[q], idxs[q], p_new[q]
            @inbounds s.momentum.x[I...] = pn[1]
            @inbounds s.momentum.y[I...] = pn[2]
            @inbounds s.momentum.z[I...] = pn[3]
            heating && (@inbounds s.e_mix[I...] += heat[q])
        end
    end
    return nothing
end

@kernel function contact_kernel!(contact, stage, transfer, loc, states, grads, inv_dx, class, list)
    n = @index(Global, Linear)
    contact_update!(contact, stage, transfer, loc, states, grads, inv_dx, class, @inbounds list[n])
end

"""
    node_contact!(contact, grid::MultiFieldGrid, transfer, stage)

Node contact over all fields: `contact_node` at every node of the work lists. The
default of `apply_contact!` on a MultiFieldGrid.
"""
function node_contact!(contact::AbstractContact, grid::MultiFieldGrid{T, N}, transfer, stage) where {T, N}
    N == 1 && return nothing
    cn = grid.contact_nodes
    cn.ready || error("apply_contact!: call prepare_contact!(contact, grid, particle_sets, spline) after the P2G first")
    states  = map(f -> f.state_write, grid.fields)
    loc     = node_location(grid, contact_normals(contact))
    backend = KernelAbstractions.get_backend(first(states).mass)
    kernel  = list_kernel(contact_kernel!, backend)
    foreach(cn.lists, cn.counts, node_classes(Val(N))) do list, n, class
        n > 0 && kernel(contact, stage, transfer, loc, states, grid.mass_gradient, grid.inv_dx, class, list; ndrange = n)
        nothing
    end
    KernelAbstractions.synchronize(backend)
    return nothing
end
