# ---------------------------------------------------------------------------- #
#                         Particle sorting (Morton order)                      #
# ---------------------------------------------------------------------------- #
# Sorts every particle set along the Morton (Z-order) curve of the grid nodes, so
# that particles with neighbouring stencils are neighbours in memory.
#
#   code = interleaved bits of the lowest stencil node (i, j, k), 21 bits per axis
#
# Properties of the code (also what a domain decomposition can build on):
#   - It only depends on the position and the node lattice (origin, dx), not on the
#     particle set, the device or the active tiles.
#   - Tiles are aligned blocks of nodes: code >> MORTON_TILE_BITS is the Morton code
#     of the tile, and all particles of a tile are contiguous after the sort.
#
# Particles have no fixed index: `id` identifies a particle. Per-particle data
# outside of the particle set must follow the sort in `permute_particle_data!`.
#
# AcceleratedKernels (AK) runs the loops and the sort: threads on the CPU, kernels on
# the GPU.
# ---------------------------------------------------------------------------- #
const MORTON_BITS      = 21                         # 3 × 21 bits fit into a UInt64
const MORTON_BIAS      = 1 << (MORTON_BITS - 1)     # node indices are signed (open domain)
const MORTON_MAX       = (1 << MORTON_BITS) - 1
const MORTON_TILE_BITS = 3 * TILE_SHIFT             # node bits inside a tile

"""Spread the lowest 21 bits of `x`: bit n moves to bit 3n."""
@inline function spread_bits(x::UInt64)
    x &= 0x00000000001fffff
    x = (x | (x << 32)) & 0x001f00000000ffff
    x = (x | (x << 16)) & 0x001f0000ff0000ff
    x = (x | (x << 8))  & 0x100f00f00f00f00f
    x = (x | (x << 4))  & 0x10c30c30c30c30c3
    x = (x | (x << 2))  & 0x1249249249249249
    return x
end

"""
    morton_code(i, j, k) -> UInt64

Morton code of node (i, j, k) (1-based, may be <= 0). Nodes beyond ±2^20 are clamped
to the border: they are sorted less well, nothing else depends on the code.
"""
@inline function morton_code(i, j, k)
    axis_bits(n) = spread_bits(clamp(n - 1 + MORTON_BIAS, 0, MORTON_MAX) % UInt64)
    return axis_bits(i) | (axis_bits(j) << 1) | (axis_bits(k) << 2)
end

"""Morton codes of all `positions` (on their backend)."""
function morton_codes(positions, origin, inv_dx, spline)
    codes = similar(positions.x, UInt64)
    AK.foreachindex(codes) do p_idx
        grid_pos = grid_position(positions[p_idx], inv_dx, origin)
        # lost particles (NaN, far outside) go to the end
        codes[p_idx] = grid_pos_representable(grid_pos) ?
                       morton_code(get_support_base(spline, grid_pos)...) : typemax(UInt64)
    end
    return codes
end

"""
    sort_particles!(particle_set, origin, inv_dx, spline) -> perm

Sorts one particle set in Morton order (needs its reorder buffer). New particle `i`
is the old particle `perm[i]`.
"""
function sort_particles!(ps::SoAParticleSet, origin, inv_dx, spline)
    particles, buffer = ps.particles, ps.particles_buffer
    isnothing(buffer) &&
        throw(ArgumentError("sort_particles! needs a reorder buffer: SimulationSetup(sort_interval = n) or particle_buffer = true"))

    codes = morton_codes(particles.pos, origin, inv_dx, spline)
    perm  = AK.sortperm!(similar(codes, Int32), codes)
    AK.foreachindex(i -> buffer[i] = particles[perm[i]], perm)

    ps.particles, ps.particles_buffer = buffer, particles
    return perm
end

# ---- per-particle data outside of the particle sets -------------------------- #
"""Reorder the per-particle data that `grid` keeps for particle set `s`."""
permute_particle_data!(grid::AbstractGrid, s, perm)   = nothing
permute_particle_data!(grid::MultiFieldGrid, s, perm) = _permute_masks!(grid.fracture, s, perm)

# FractureContact: the next G2P reads the field masks. grad_D is only used between the
# P2G and prepare_contact! of the same step and needs no reordering.
_permute_masks!(::Nothing, s, perm) = nothing
function _permute_masks!(fr::FractureFields, s, perm)
    masks = fr.masks[s]
    copyto!(masks, masks[perm])
    return nothing
end

# ---- model ------------------------------------------------------------------- #
"""
    sort_particles!(model)

Sorts all particle sets in Morton order. `solve!` does it every `sort_interval` steps
(`SimulationSetup(sort_interval = n)`). Allowed between two steps or, as in `step!`,
right before `grid_reset!`.
"""
function sort_particles!(model::MPMModel)
    grid = model.grid
    foreach(model.particle_sets, tuple_indices(model.particle_sets)) do ps, s
        perm = sort_particles!(ps, grid.origin, grid.inv_dx, model.shapefunction)
        permute_particle_data!(grid, s, perm)
    end
    return nothing
end

"""Called once per step: sorts every `model.sort_interval` steps (0: never)."""
function sort_if_due!(model::MPMModel)
    model.sort_interval > 0 || return nothing
    model.steps_since_sort += 1
    model.steps_since_sort >= model.sort_interval || return nothing
    model.steps_since_sort = 0
    return sort_particles!(model)
end