# ---------------------------------------------------------------------------- #
#             Fracture contact: per-particle field choice (G2P2G side)          #
# ---------------------------------------------------------------------------- #
# Every contact group g has K = 1 + split + dust fields of a MultiFieldGrid
# (layout: src/contact/fracture.jl). A particle of g writes, per node of its
# P2G stencil, to one of them:
#
#   dust    the particle was completely damaged at the start of the step
#           (is_fractured; decided one step late, so the dust tiles can be
#           activated before the step)
#   split   intact particle at a damaged node I (D_I ≥ D_split) with
#           ∇D_p · ∇D_I < 0 (Homel & Herbold 2017): the other side of the crack.
#           ∇D_I is the ∇D_p of the winner (below); in the first step of a new
#           crack there is no winner yet, then the gradient of the nodal damage
#           field is used (one step less delay, zero at the crack center)
#   base    otherwise
#
# The choice is stored per particle as a mask of 2 bits per stencil node
# (27 nodes × 2 bits in a UInt64, slot 0 = base, 1 = split, 2 = dust). The next
# G2P reads every node from exactly the field the particle wrote to.
#
# Damage data per group, double buffered like the grid states, in the layout
# of the base field of the group (whose tiles cover every particle of the group):
#
#   mD        Σ N m_p D_p                       nodal damage D_I = mD / (m_base + mX)
#   mX        mass of the split / dust fields   (m_base: mass of the base field there);
#             at the node                        summed on the grid after the P2G
#   winner    particle with the largest |∇D_p|  key (|∇D_p| Float32 bits) << 32
#                                                | set << 28 | particle, atomic max
#   gD        ∇D_p of the winner                filled after the P2G
#
# ∇D_I is nonlocal (the gradient of the winner, not the gradient of the nodal
# damage field, which vanishes at the center of a crack). The particle gradient
# is the MLS gradient of the nodal damage of the G2P stencil, restricted to the
# nodes with mass: ∇D_p = Σ_I (D_I - D̄) N_I M⁻¹ (x_I - x_p), D̄ = Σ N D_I / Σ N.
#
# Step (SparseGrid):
#   grid_reset!    base fields: tiles of all particles of the group; damage
#                  buffers swap; dust fields: tiles of the dust particles; split
#                  fields: tiles of the damaged nodes of the (new) read state
#   g2p2g!         G2P by mask, ∇D_p; P2G: field choice, scatter, damage data
#   prepare_contact!  list of the contact nodes, mass gradient there; mX, winners -> gD
#   apply_contact!    contact at the listed nodes
#
# Costs: an intact particle in the base field scatters nothing extra (a damaged one mD) and only
# stores its mask / ∇D when they change / when it can be a winner. Every lookup
# of the split / dust fields only happens for particles that use them; with
# split = true an intact particle with ∇D_p ≠ 0 looks up the read damage at its
# P2G stencil. Without split no damage data exist at all (dust needs only the
# mask), without split and dust there is no field choice (one
# field per group, like BardenhagenContact).
# ---------------------------------------------------------------------------- #
const FIELD_SLOT_BASE  = 0
const FIELD_SLOT_SPLIT = 1
const FIELD_SLOT_DUST  = 2
const MAX_FRACTURE_SETS      = 15          # 4 bits in the winner key
const MAX_FRACTURE_PARTICLES = 1 << 28     # 28 bits in the winner key

# ---- material interface ----------------------------------------------------- #
"""Damage D ∈ [0, 1] of a particle (0 for materials without damage)."""
@inline particle_damage(material, state, ::Type{T}) where {T} = zero(T)
@inline particle_damage(mat::SolidMaterial, st::SolidMaterialState, ::Type{T}) where {T} =
    T(strength_damage(st.damage_state))

"""True if the particle is completely damaged (dust field of FractureContact)."""
@inline particle_dust(material, state) = false
@inline particle_dust(mat::SolidMaterial, st::SolidMaterialState) = is_fractured(mat.damage, st.damage_state)


# ---- mask ------------------------------------------------------------------- #
@inline _mask_slot(mask::UInt64, n) = Int((mask >> (2 * n)) & 0x3)
@inline _mask_set(mask::UInt64, n, slot) = mask | (UInt64(slot) << (2 * n))
const _MASK_LO = 0x5555555555555555

"""True if any node of the mask uses `slot` (1 or 2)."""
@inline function _mask_has(mask::UInt64, slot)
    lo = mask & _MASK_LO
    hi = (mask >> 1) & _MASK_LO
    return slot == FIELD_SLOT_SPLIT ? (lo & ~hi) != 0 : (hi & ~lo) != 0
end

"""True if any of the `n_nodes` nodes uses `slot` (0, 1 or 2)."""
@inline function _mask_uses(mask::UInt64, slot, n_nodes)
    slot == FIELD_SLOT_BASE || return _mask_has(mask, slot)
    return (mask | (mask >> 1)) & _MASK_LO != _mask_all(1, n_nodes)
end

"""Mask with every one of `n_nodes` nodes in `slot`."""
@inline _mask_all(slot, n_nodes) = n_nodes == 0 ? UInt64(0) :
    (UInt64(slot) * _MASK_LO) & (typemax(UInt64) >> (64 - 2 * n_nodes))


# ---- damage buffers --------------------------------------------------------- #
struct DamageNode{T}
    mD::T
    mX::T
    winner::UInt64
    gD::SVector{3, T}
end

function _allocate_damage(backend, ::Type{T}, dims) where {T}
    z(TT) = _to_backend(backend, zeros(TT, dims))
    gD = StructArray{SVector{3, T}}((x = z(T), y = z(T), z = z(T)))
    return StructArray{DamageNode{T}}((mD = z(T), mX = z(T), winner = z(UInt64), gD = gD))
end
_allocate_damage(field::AbstractGrid, state) =
    _allocate_damage(KernelAbstractions.get_backend(state.mass), eltype(state.mass), size(state.mass))

function _clear_damage!(d, cols)
    for a in (d.mD, d.mX, d.winner, d.gD.x, d.gD.y, d.gD.z)
        fill!(_damage_view(a, cols), 0)
    end
    return nothing
end
_damage_view(a, ::Colon) = a
_damage_view(a, cols)    = view(a, :, cols)

# used part of a buffer: everything (dense) or the tiles of the state it belongs to
_damage_cols(::DenseGrid, n_tiles)  = Colon()
_damage_cols(::SparseGrid, n_tiles) = 1:n_tiles
_n_read_tiles(f::DenseGrid)   = 0
_n_read_tiles(f::SparseGrid)  = f.n_active_read

# a grown write pool needs a larger buffer (zero); never shrinks
_fit_damage(d, ::DenseGrid) = d
_fit_damage(d, field::SparseGrid) =
    size(d.mD, 2) >= pool_tiles(field) ? d : _allocate_damage(field, field.state_write)


# ---- state on the MultiFieldGrid -------------------------------------------- #
"""
State of the per-particle field choice of `FractureContact` (one per MultiFieldGrid).
"""
mutable struct FractureFields{C <: FractureContact, SF, SG, DB, MK, GD}
    contact::C
    set_fields::SF          # NTuple{n_sets, NTuple{3, Int}}: (base, split, dust) field of every set
    set_group::SG           # NTuple{n_sets, Int}: contact group of every set
    damage_read::DB         # NTuple{n_groups, StructArray{DamageNode}}, base field read layout
    damage_write::DB        # same, base field write layout
    masks::MK               # NTuple{n_sets, vector of UInt64}: field mask of every particle
    grad_D::GD              # NTuple{n_sets, StructArray{SVector{3, T}}}: ∇D_p of the last G2P
end

n_groups(fr::FractureFields) = length(fr.damage_read)

_base_field(fr::FractureFields, g)  = (g - 1) * fields_per_group(fr.contact) + 1
_split_field(fr::FractureFields, g) = _base_field(fr, g) + split_slot(fr.contact)
_dust_field(fr::FractureFields, g)  = _base_field(fr, g) + dust_slot(fr.contact)

"""
    FractureFields(contact, fields, set_group, particle_sets)

Field layout and buffers for the groups `set_group[s]` of the particle sets;
`fields` are the K fields per group of the MultiFieldGrid (group-major).
"""
function FractureFields(contact::FractureContact, fields::Tuple, set_group::NTuple{NS, Int},
                        particle_sets::Tuple) where {NS}
    K  = fields_per_group(contact)
    NG = length(fields) ÷ K
    NG * K == length(fields) || error("FractureFields: $(length(fields)) fields are no multiple of $K")
    NS <= MAX_FRACTURE_SETS  || error("FractureContact supports at most $MAX_FRACTURE_SETS particle sets")
    all(ps -> length(ps.particles) < MAX_FRACTURE_PARTICLES, particle_sets) ||
        error("FractureContact supports at most $(MAX_FRACTURE_PARTICLES - 1) particles per set")

    base(g) = (g - 1) * K + 1
    set_fields = map(set_group) do g
        (base(g), contact.split ? base(g) + split_slot(contact) : base(g),
                  contact.dust  ? base(g) + dust_slot(contact)  : base(g))
    end
    T       = eltype(first(fields).state_read.mass)
    backend = KernelAbstractions.get_backend(first(fields).state_read.mass)

    # damage data only for the crack side choice (empty buffers otherwise)
    bases   = ntuple(g -> fields[base(g)], NG)
    damage(f, st) = contact.split ? _allocate_damage(f, st) :
                                    _allocate_damage(backend, T, map(_ -> 0, size(st.mass)))
    d_read  = map(f -> damage(f, f.state_read),  bases)
    d_write = map(f -> damage(f, f.state_write), bases)

    masks   = map(ps -> _to_backend(backend, zeros(UInt64, length(ps.particles))), particle_sets)
    grad_D  = map(particle_sets) do ps
        z() = _to_backend(backend, zeros(T, length(ps.particles)))
        StructArray{SVector{3, T}}((x = z(), y = z(), z = z()))
    end
    return FractureFields(contact, set_fields, set_group, d_read, d_write, masks, grad_D)
end

"""
    attach_fracture(contact, grid, particle_sets)

The grid with the state of the per-particle field choice (FractureContact);
every other contact returns the grid unchanged.
"""
attach_fracture(contact::AbstractContact, grid, particle_sets) = grid
function attach_fracture(c::FractureContact, grid::MultiFieldGrid, particle_sets)
    (c.split | c.dust) || return grid       # one fixed field per group, no field choice
    K  = fields_per_group(c)
    fr = FractureFields(c, grid.fields, map(f -> (f - 1) ÷ K + 1, grid.set_field), particle_sets)
    return MultiFieldGrid(grid.fields, grid.mass_gradient, grid.set_field, fr, grid.contact_nodes, grid.origin, grid.inv_dx)
end

_fit_fracture!(::Nothing, grid) = nothing
function _fit_fracture!(fr::FractureFields, grid::MultiFieldGrid)
    fr.contact.split || return nothing
    fr.damage_write = ntuple(g -> _fit_damage(fr.damage_write[g], grid.fields[_base_field(fr, g)]), n_groups(fr))
    return nothing
end

"""
    fracture_field_usage(model) -> NTuple{n_sets, NamedTuple{(:base, :split, :dust), NTuple{3, Int}}}

Diagnostics of `FractureContact`: number of particles of every set that wrote to
the crack side field (`split`) or the dust field (`dust`) at at least one node in
the last P2G; `base`: the others. All zero splits / dusts without a field choice.
"""
function fracture_field_usage(model)
    fr = model.grid isa MultiFieldGrid ? model.grid.fracture : nothing
    return map(tuple_indices(model.particle_sets)) do s
        n = length(model.particle_sets[s].particles)
        isnothing(fr) && return (base = n, split = 0, dust = 0)
        masks = Array(fr.masks[s])
        n_split = count(m -> _mask_has(m, FIELD_SLOT_SPLIT), masks)
        n_dust  = count(m -> _mask_has(m, FIELD_SLOT_DUST), masks)
        (base = n - count(m -> m != 0, masks), split = n_split, dust = n_dust)
    end
end

fracture_to_cpu(::Nothing) = nothing
fracture_to_cpu(fr::FractureFields) = FractureFields(
    fr.contact, fr.set_fields, fr.set_group,
    map(d -> adapt(Array, d), fr.damage_read), map(d -> adapt(Array, d), fr.damage_write),
    map(m -> adapt(Array, m), fr.masks), map(g -> adapt(Array, g), fr.grad_D))


# ---------------------------------------------------------------------------- #
#                               Grid accesses                                  #
# ---------------------------------------------------------------------------- #
# Read / write access of one particle set: its three candidate fields (base,
# split, dust; disabled ones repeat the base field) and the damage buffer of
# its group. bind_g2p / bind_p2g turn them into accesses of one particle.
struct FractureReadAccess{A, DS, MK, C}
    fields::NTuple{3, A}
    damage::DS              # damage read buffer of the group
    masks::MK
    contact::C
end
struct FractureWriteAccess{A, DS, MK, GD, C}
    fields::NTuple{3, A}
    damage::DS              # damage write buffer of the group
    masks::MK
    grad_D::GD
    set::Int
    contact::C
end
Adapt.@adapt_structure FractureReadAccess
Adapt.@adapt_structure FractureWriteAccess

function _read_access(g::MultiFieldGrid, fr::FractureFields, s)
    f = fr.set_fields[s]
    return FractureReadAccess(map(i -> read_access(g.fields[i]), f), fr.damage_read[fr.set_group[s]], fr.masks[s],
                              fr.contact)
end
function _write_access(g::MultiFieldGrid, fr::FractureFields, s)
    f = fr.set_fields[s]
    acc = map(i -> write_access(g.fields[i]), f)
    return FractureWriteAccess(acc, fr.damage_write[fr.set_group[s]], fr.masks[s], fr.grad_D[s], s, fr.contact)
end

# one particle: G2P side
struct BoundFractureRead{A, DS, C}
    fields::NTuple{3, A}
    damage::DS
    mask::UInt64            # fields of the last P2G
    contact::C
end
# one particle: P2G side
struct BoundFractureWrite{A, DS, R, MK, GD, C, T}
    fields::NTuple{3, A}
    damage::DS
    read::R                 # BoundFractureRead: read damage for the field choice
    masks::MK
    grad_D::GD
    contact::C
    dust::Bool              # dust particle (state at the start of the step)
    gD::SVector{3, T}       # ∇D_p
    D::T                    # D_p after the update (damage data, split only)
    key::UInt64             # winner key (0: no gradient / no split)
    mask_old::UInt64        # mask of the last P2G (stored only if it changes)
end

@inline bind_g2p(g::FractureReadAccess, p_idx) = BoundFractureRead(g.fields, g.damage, g.masks[p_idx], g.contact)

@inline position_ok(g::Union{FractureReadAccess, FractureWriteAccess, BoundFractureRead}, pos) =
    position_ok(g.fields[1], pos)
@inline record_miss!(g::Union{FractureWriteAccess, BoundFractureWrite}) = record_miss!(g.fields[1])

# ---- stencil cache: caches of the used fields + the mask -------------------- #
struct FieldCache{C}
    caches::NTuple{3, C}
    lo::NTuple{3, Int}      # lowest node of the stencil
    w::Int                  # stencil width
    mask::UInt64
end
# number (0-based) of a node in the stencil with the lowest node `lo` and width `w`
@inline _stencil_n(lo, w, i, j, k) = (i - lo[1]) + w * ((j - lo[2]) + w * (k - lo[3]))
@inline _stencil_n(c::FieldCache, i, j, k) = _stencil_n(c.lo, c.w, i, j, k)

const EMPTY_STENCIL = StencilTiles(ntuple(_ -> Int32(0), Val(8)), 0, 0, 0)
@inline _empty_cache(::DenseAccess)  = nothing
@inline _empty_cache(::SparseAccess) = EMPTY_STENCIL
@inline _cache_if(use, a, spline, base) = use ? stencil_cache(a, spline, base) : _empty_cache(a)

@inline function _stencil_frame(spline, base)
    off = get_support_offsets(spline)[1]
    return (base[1] + first(off), base[2] + first(off), base[3] + first(off)), length(off)
end

@inline function _field_cache(fields, spline, base, mask, use_base::Bool)
    lo, w  = _stencil_frame(spline, base)
    caches = (_cache_if(use_base, fields[1], spline, base),
              _cache_if(_mask_has(mask, FIELD_SLOT_SPLIT), fields[2], spline, base),
              _cache_if(_mask_has(mask, FIELD_SLOT_DUST),  fields[3], spline, base))
    return FieldCache(caches, lo, w, mask)
end

# G2P: the base cache is always needed (damage buffer layout)
@inline stencil_cache(g::BoundFractureRead, spline, base) = _field_cache(g.fields, spline, base, g.mask, true)

# heating: read state of the fields chosen by the P2G
@inline reference_cache(g::BoundFractureRead, spline, base, wc::FieldCache) =
    _field_cache(g.fields, spline, base, wc.mask, true)

# ---- node lookup: the field of the mask ------------------------------------- #
# The index of a node carries the access of its field (chosen once per node with `pick`:
# a run time index into the tuple of accesses would copy all of them to the stack)
@inline function node_slot(g::BoundFractureRead, c::FieldCache, i, j, k)
    s = _mask_slot(c.mask, _stencil_n(c, i, j, k)) + 1
    a = pick(g.fields, s)
    I, status = node_slot(a, pick(c.caches, s), i, j, k)
    return (a, I), status
end
@inline node_mass(g::BoundFractureRead, (a, I))     = node_mass(a, I)
@inline node_momentum(g::BoundFractureRead, (a, I)) = node_momentum(a, I)
@inline node_e_mix(g::BoundFractureRead, (a, I))    = node_e_mix(a, I)

# ---- G2P: ∇D_p -------------------------------------------------------------- #
@inline init_field_data(::BoundFractureRead, ::Type{T}) where {T} =
    (zero(SVector{3, T}), zero(SVector{3, T}), zero(T), zero(T))     # Σ D ∇N, Σ ∇N, Σ N D, Σ N

@inline function accumulate_field_data(g::BoundFractureRead, fd, c::FieldCache, i, j, k, N, grad_N)
    g.contact.split || return fd                    # ∇D only for the crack side choice
    I, status = node_slot(g.fields[1], c.caches[1], i, j, k)
    status == NODE_OK || return fd
    # the node has mass (the kernel only calls this for massive nodes of the read
    # field); its group mass is only needed where there is damage
    mD = g.damage.mD[I...]
    mD > 0 || return (fd[1], fd[2] + grad_N, fd[3], fd[4] + N)
    D  = mD / (g.fields[1].state.mass[I...] + g.damage.mX[I...])
    return (fd[1] + D * grad_N, fd[2] + grad_N, fd[3] + N * D, fd[4] + N)
end

# ---- P2G: field choice ------------------------------------------------------ #
@inline function bind_p2g(g::FractureWriteAccess, gr::BoundFractureRead, fd, p_idx,
                          material, state_old, state_new)
    T = typeof(fd[3])
    gD = fd[4] > 0 ? fd[1] - (fd[3] / fd[4]) * fd[2] : zero(SVector{3, T})
    D  = g.contact.split ? clamp(particle_damage(material, state_new, T), zero(T), one(T)) : zero(T)
    dust = g.contact.dust & particle_dust(material, state_old)
    g32  = Float32(norm(gD))            # always 0 without split (no ∇D accumulated)
    key  = g32 > 0 ? (UInt64(reinterpret(UInt32, g32)) << 32) | (UInt64(g.set) << 28) | UInt64(p_idx) : UInt64(0)
    return BoundFractureWrite(g.fields, g.damage, gr, g.masks, g.grad_D, g.contact,
                              dust, gD, D, key, gr.mask)
end

@inline function stencil_cache(g::BoundFractureWrite, spline, base)
    lo, w   = _stencil_frame(spline, base)
    n_nodes = w^3
    mask = if g.dust
        _mask_all(FIELD_SLOT_DUST, n_nodes)
    elseif g.contact.split & (g.key != 0)
        _split_mask(g, spline, base, lo, w)
    else
        UInt64(0)
    end
    c = _field_cache(g.fields, spline, base, mask, true)
    mask == 0 && return c
    return FieldCache(c.caches, c.lo, c.w, _existing_nodes(g, c, mask))
end

# Fallback: a node whose chosen field has no active tile goes to the base field
# (no lost write; e.g. damage that jumped outside of the step, the dust tiles are
# activated at the next reset). Only for particles with a dust / split choice.
@inline function _existing_nodes(g::BoundFractureWrite, c::FieldCache, mask::UInt64)
    w = c.w
    for dk in 0:w-1, dj in 0:w-1, di in 0:w-1
        n = di + w * (dj + w * dk)
        s = _mask_slot(mask, n)
        s == FIELD_SLOT_BASE && continue
        _, status = node_slot(pick(g.fields, s + 1), pick(c.caches, s + 1), c.lo[1] + di, c.lo[2] + dj, c.lo[3] + dk)
        status == NODE_INACTIVE && (mask &= ~(UInt64(0x3) << (2 * n)))
    end
    return mask
end

# crack side per node: damaged node of the read state and ∇D_p · ∇D_I < 0
@inline function _split_mask(g::BoundFractureWrite, spline, base, lo, w)
    r       = g.read
    rc      = stencil_cache(r.fields[1], spline, base)       # read damage (base layout) at this stencil
    D_split = typeof(g.D)(g.contact.D_split)
    mask    = UInt64(0)
    for dk in 0:w-1, dj in 0:w-1, di in 0:w-1
        I, status = node_slot(r.fields[1], rc, lo[1] + di, lo[2] + dj, lo[3] + dk)
        status == NODE_OK || continue
        _nodal_damage(r, I) >= D_split || continue
        i, j, k = lo[1] + di, lo[2] + dj, lo[3] + dk
        # ∇D_I: gradient of the winner; a fresh crack has no winner yet (its particle
        # gradients appear one step later): then the gradient of the nodal damage
        gI = r.damage.winner[I...] != 0 ? r.damage.gD[I...] : _nodal_damage_gradient(r, I, i, j, k)
        if dot(g.gD, gI) < 0
            mask = _mask_set(mask, di + w * (dj + w * dk), FIELD_SLOT_SPLIT)
        end
    end
    return mask
end

# Nodal damage D_J = mD / (m_base + mX) of the read state (0 without mass)
@inline function _nodal_damage(r::BoundFractureRead, J)
    mD = r.damage.mD[J...]
    mD > 0 || return zero(mD)
    return mD / (r.fields[1].state.mass[J...] + r.damage.mX[J...])
end

# Fallback ∇D_I: B-spline gradient of the nodal damage at node I (as the
# SplineMassGradient), in the difference form Σ_J ∇N_J(x_I) (D_J - D_I) over the
# nodes with mass, so a free surface (no mass outside) gives no gradient. Only the
# direction is used (scale 1/Δx dropped). Only at damaged nodes without a winner,
# i.e. in the first step of a new crack.
@inline function _nodal_damage_gradient(r::BoundFractureRead, I, i, j, k)
    a   = r.fields[1]
    nc  = _neighbour_cache(a, i, j, k)
    D_I = _nodal_damage(r, I)
    T   = typeof(D_I)
    function dD(ii, jj, kk)
        J, status = node_slot(a, nc, ii, jj, kk)
        status == NODE_OK || return zero(T)
        a.state.mass[J...] + r.damage.mX[J...] > sqrt(floatmin(T)) || return zero(T)
        return _nodal_damage(r, J) - D_I
    end
    return -_spline_gradient(dD, i, j, k, one(T))     # _spline_gradient: outward (minus) convention
end
@inline _neighbour_cache(::DenseAccess, i, j, k)  = nothing
@inline _neighbour_cache(a::SparseAccess, i, j, k) = find_stencil_tiles(a.map, (i, j, k), -1, 1)

@inline function node_slot(g::BoundFractureWrite, c::FieldCache, i, j, k)
    s = _mask_slot(c.mask, _stencil_n(c, i, j, k)) + 1
    a = pick(g.fields, s)
    I, status = node_slot(a, pick(c.caches, s), i, j, k)
    Ib, status_b = s == 1 ? (I, status) : node_slot(g.fields[1], c.caches[1], i, j, k)
    return (a, s, I, Ib, status_b == NODE_OK), status
end

@inline function scatter!(g::BoundFractureWrite, (a, s, I, Ib, base_ok), dm, p::SVector{3}, f::SVector{3})
    scatter!(a, I, dm, p, f)
    if g.contact.split & base_ok        # damage data of the group (base field layout)
        d = g.damage
        g.D    > 0 && atomic_add!(d.mD, Ib, dm * g.D)
        g.key  > 0 && atomic_max!(d.winner, Ib, g.key)
    end
    return nothing
end
@inline scatter_energy!(g::BoundFractureWrite, (a, s, I, Ib, ok), e) = scatter_energy!(a, I, e)

@inline function finish_p2g!(g::BoundFractureWrite, c::FieldCache, p_idx)
    c.mask != g.mask_old && (g.masks[p_idx] = c.mask)
    if g.key != 0               # only a particle with a key can be the winner of a node
        g.grad_D.x[p_idx] = g.gD[1]
        g.grad_D.y[p_idx] = g.gD[2]
        g.grad_D.z[p_idx] = g.gD[3]
    end
    return nothing
end


# ---------------------------------------------------------------------------- #
#                        Winner -> ∇D_I (after the P2G)                         #
# ---------------------------------------------------------------------------- #
@inline function resolve_winner!(d, grad_D, I)
    w = d.winner[I...]
    w == 0 && return nothing
    s  = Int((w >> 28) & 0xf)
    p  = Int(w & 0x0fffffff)
    gr = grad_D[s]
    d.gD.x[I...] = gr.x[p]
    d.gD.y[I...] = gr.y[p]
    d.gD.z[I...] = gr.z[p]
    return nothing
end

@kernel function resolve_winners_kernel!(base, d, grad_D)
    I = @index(Global, Cartesian)
    resolve_winner!(d, grad_D, Tuple(I))
end

function resolve_winners!(grid::MultiFieldGrid, fr::FractureFields)
    for g in 1:n_groups(fr)
        launch_on_nodes!(resolve_winners_kernel!, grid.fields[_base_field(fr, g)], fr.damage_write[g], fr.grad_D)
    end
    return nothing
end


# ---------------------------------------------------------------------------- #
#                                 Grid reset                                   #
# ---------------------------------------------------------------------------- #
"""Particle filter of the dust field activation."""
struct DustParticles{M, S}
    material::M
    states::S
end
Adapt.@adapt_structure DustParticles
@inline (f::DustParticles)(p_idx) = particle_dust(f.material, f.states[p_idx])

# split tiles: the tiles of the damaged nodes of the base read state (with or
# without a winner: a fresh crack uses the nodal damage gradient)
@kernel function flag_split_tiles_kernel!(map_split, d, base_mass, keys_base, D_split)
    l, t = @index(Global, NTuple)
    mD = d.mD[l, t]
    if mD > zero(mD) && mD >= D_split * (base_mass[l, t] + d.mX[l, t])
        insert_tile!(map_split, keys_base[t])
    end
end

# `cols`: the part of the old read buffer that holds data (of two steps ago)
function _swap_damage!(fr::FractureFields, g, base::AbstractGrid, cols)
    new_read, new_write = fr.damage_write[g], fr.damage_read[g]
    _clear_damage!(new_write, cols)
    fr.damage_read  = Base.setindex(fr.damage_read,  new_read, g)
    fr.damage_write = Base.setindex(fr.damage_write, _fit_damage(new_write, base), g)
    return nothing
end

function _grid_reset!(grid::MultiFieldGrid, fr::FractureFields, particle_sets, spline, selected)
    grid.contact_nodes.ready = false
    c = fr.contact
    for g in 1:n_groups(fr)
        in_group = map((sg, sel) -> (sg == g) & sel, fr.set_group, selected)

        # base: every particle of the group (also the damage data of the dust particles)
        base = grid.fields[_base_field(fr, g)]
        cols = _damage_cols(base, _n_read_tiles(base))
        grid_reset!(base, particle_sets, spline, in_group)
        c.split && _swap_damage!(fr, g, base, cols)

        # dust: completely damaged particles (state of the coming step start)
        c.dust && _reset_dust!(grid.fields[_dust_field(fr, g)], particle_sets, spline, in_group)

        # crack side: damaged nodes of the read state just swapped in
        c.split && _reset_split!(grid.fields[_split_field(fr, g)], base, fr.damage_read[g], c)
    end
    _fit_gradients!(grid)
    return nothing
end

_reset_dust!(field::DenseGrid, particle_sets, spline, in_group) = swap_states!(field)
function _reset_dust!(field::SparseGrid, particle_sets, spline, in_group)
    swap_states!(field)
    activate_tiles!(field) do map
        foreach(particle_sets, in_group) do ps, use
            use && register_tiles!(map, field, ps.particles.pos, spline, ACTIVATION_MARGIN,
                                   DustParticles(ps.material, ps.particles.mat_state))
        end
    end
    return nothing
end

_reset_split!(field::DenseGrid, base, d_read, c) = swap_states!(field)
function _reset_split!(field::SparseGrid, base::SparseGrid, d_read, c)
    swap_states!(field)
    n = base.n_active_read
    D_split = eltype(d_read.mD)(c.D_split)
    activate_tiles!(field) do map
        n == 0 && return nothing
        backend = KernelAbstractions.get_backend(d_read.mD)
        tile_kernel(flag_split_tiles_kernel!, backend)(map, d_read, base.state_read.mass, base.map_read.tile_keys, D_split;
                                          ndrange = (TILE_VOLUME, n))
        KernelAbstractions.synchronize(backend)
    end
    return nothing
end

# ---------------------------------------------------------------------------- #
#                                   Contact                                    #
# ---------------------------------------------------------------------------- #
function prepare_contact!(contact::FractureContact, grid::MultiFieldGrid, particle_sets, spline)
    prepare_contact_nodes!(contact, grid, particle_sets, spline)
    # damage data of the group once per step, after the P2G (for the field choice of the next step)
    if !isnothing(grid.fracture) && contact.split
        sum_side_mass!(grid, grid.fracture)
        resolve_winners!(grid, grid.fracture)
    end
    return nothing
end

# Mass of the split and dust fields at the nodes of the base field. It is already on the
# grid: summed here instead of a further atomic add per particle and node in the P2G. A node
# with mass in one of these fields lies in a shared tile, everywhere else mX stays 0.
@kernel function side_mass_kernel!(mX, loc, base, sides, masses)
    node = @index(Global, Linear)
    sum_side_mass_node!(mX, loc, base, sides, masses, node)
end
@inline function sum_side_mass_node!(mX, loc, base, sides::Tuple, masses::Tuple, node)
    I = field_index(loc, node, base)
    _exists(I) || return nothing
    @inbounds mX[I...] = sum(map((f, m) -> _node_value(m, field_index(loc, node, f)), sides, masses))
    return nothing
end

function sum_side_mass!(grid::MultiFieldGrid, fr::FractureFields)
    loc = node_location(grid)
    n_nodes(loc, grid) == 0 && return nothing
    backend = KernelAbstractions.get_backend(first(grid.fields).state_write.mass)
    for g in 1:n_groups(fr)
        sides  = fr.contact.dust ? (_split_field(fr, g), _dust_field(fr, g)) : (_split_field(fr, g),)
        masses = map(f -> grid.fields[f].state_write.mass, sides)
        list_kernel(side_mass_kernel!, backend)(fr.damage_write[g].mX, loc, _base_field(fr, g), sides, masses;
                                                ndrange = n_nodes(loc, grid))
    end
    KernelAbstractions.synchronize(backend)
    return nothing
end

# mass gradient: the candidate fields of the set and the field masks of the last P2G
_particle_fields(grid::MultiFieldGrid, fr::FractureFields, s) = fr.set_fields[s], fr.masks[s]
