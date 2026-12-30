abstract type AbstractGrid end


@kwdef struct GridNode{T}
    mass::T
    momentum::SVector{3, T}
    force::SVector{3, T}
    e_mix::T    # for booking transfer losses as heat
end

function Base.zero(::Type{GridNode{T}}) where {T}
    return GridNode(mass=zero(T), momentum=zero(SVector{3, T}), force=zero(SVector{3, T}), e_mix=zero(T))
end

"""All node arrays of a grid state (the components of momentum and force separately)."""
node_arrays(s) = (s.mass, s.momentum.x, s.momentum.y, s.momentum.z, s.force.x, s.force.y, s.force.z, s.e_mix)


# ---------------------------------------------------------------------------- #
#                         Interface for the grid itself                        #
# ---------------------------------------------------------------------------- #
# Every grid implements
#   grid_reset!(grid, particle_sets, spline, selected = all_sets(particle_sets))
#       swap read <-> write, clear the new write state and prepare it for the next
#       G2P2G step (SparseGrid: activate the tiles around the `selected` sets)
#   grid_kick!(grid, dt)                 momentum += dt * force on the write state
#   read_access / write_access           device views (src/grids/grid_access.jl)

"""Selection flags of `grid_reset!` / `activate_tiles!`: every particle set."""
@inline all_sets(particle_sets::Tuple) = map(Returns(true), particle_sets)

"""
    field_grid(grid, s)

Grid that particle set `s` reads from and scatters into: the grid itself for a
single-field grid, the field of the set for a MultiFieldGrid.
"""
@inline field_grid(grid::AbstractGrid, s) = grid


# ---------------------------------------------------------------------------- #
#                                Single grids                                  #
# ---------------------------------------------------------------------------- #
include("grids/domain.jl")
include("grids/dense_grid.jl")
include("grids/tile_keys.jl")
include("grids/tile_map.jl")
include("grids/sparse_grid.jl")

"""A grid with one velocity field (every grid except the MultiFieldGrid)."""
const SingleFieldGrid = Union{DenseGrid, SparseGrid}

"""Clear the arrays of the write state that hold data."""
function clear_write_state!(grid::SingleFieldGrid)
    foreach(a -> fill!(active_view(grid, a), zero(eltype(a))), node_arrays(grid.state_write))
    return nothing
end

function swap_states!(grid::DenseGrid)
    grid.state_read, grid.state_write = grid.state_write, grid.state_read
    clear_write_state!(grid)
    return nothing
end

grid_reset!(grid::DenseGrid, particle_sets, spline, selected = all_sets(particle_sets)) = swap_states!(grid)


# ---------------------------------------------------------------------------- #
#                                  Grid Access                                 #
# ---------------------------------------------------------------------------- #
include("grids/grid_access.jl")


# ---------------------------------------------------------------------------- #
#                      Node kernels (all single-field grids)                   #
# ---------------------------------------------------------------------------- #
# One kernel per node operation for both grid types: the launch runs over
# node_range(grid) and the kernel finds the global node index with node_index
# (see grid_access.jl). Kick, external forces, walls and self-gravity use it.
# Work-group sizes of launches whose size changes from step to step. The CPU backend (PoCL)
# derives the size from the ndrange and compiles the kernel again for every new one, which
# takes longer than the kernel itself: fixed size there. GPUs choose it from the kernel.
tile_kernel(kernel::K, backend) where {K} = kernel(backend)                             # ndrange (TILE_VOLUME, n)
tile_kernel(kernel::K, backend::CPU) where {K} = kernel(backend, (TILE_VOLUME, 1))
list_kernel(kernel::K, backend) where {K} = kernel(backend)                             # ndrange n
list_kernel(kernel::K, backend::CPU) where {K} = kernel(backend, TILE_VOLUME)

_node_kernel(kernel::K, ::DenseGrid, backend) where {K}  = kernel(backend)
_node_kernel(kernel::K, ::SparseGrid, backend) where {K} = tile_kernel(kernel, backend)

"""
    launch_on_nodes!(kernel, grid, args...)

Run `kernel(write_access(grid), args...)` on every node of the write state
(SparseGrid: of its active tiles).
"""
function launch_on_nodes!(kernel::K, grid::SingleFieldGrid, args...) where {K}
    range = node_range(grid)
    prod(range) == 0 && return nothing
    backend = KernelAbstractions.get_backend(grid.state_write.mass)
    _node_kernel(kernel, grid, backend)(write_access(grid), args...; ndrange = range)
    KernelAbstractions.synchronize(backend)
    return nothing
end

@kernel function kick_kernel!(g, dt)
    I   = @index(Global, Cartesian)
    idx = Tuple(I)
    set_momentum!(g, idx, node_momentum(g, idx) + dt * node_force(g, idx))
end

grid_kick!(grid::SingleFieldGrid, dt_kick) = launch_on_nodes!(kick_kernel!, grid, dt_kick)


# ---------------------------------------------------------------------------- #
#                     Multi-field grid (one field per body)                    #
# ---------------------------------------------------------------------------- #
include("grids/multi_field_grid.jl")
