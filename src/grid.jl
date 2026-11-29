abstract type AbstractGrid end


@kwdef struct GridNode{T}
    mass::T
    momentum::SVector{3, T}
    force::SVector{3, T}
    e_mix::T    # For booking transfer losses as hear
end

function Base.zero(::Type{GridNode{T}}) where {T}
    return GridNode(mass=zero(T), momentum=zero(SVector{3, T}), force=zero(SVector{3, T}), e_mix=zero(T))
end


# ---------------------------------------------------------------------------- #
#                         Interface for the grid itself                        #
# ---------------------------------------------------------------------------- #
"""
    grid_reset!(grid, particle_sets, spline, selected = all_sets(particle_sets))
Resets the grid for the next time step, as `grid_reset!(grid)`, and prepares the
write state for the next g2p2g step. For a SparseGrid this activates the tiles
around the current positions of the `selected` particle sets (`NTuple{N, Bool}`,
one flag per set; the fields of a MultiFieldGrid only see their own sets); for a
DenseGrid it does nothing extra.
"""
function grid_reset!(grid::AbstractGrid, particle_sets, spline, selected = all_sets(particle_sets))
    return grid_reset!(grid)
end

"""Selection flags of `grid_reset!` / `activate_tiles!`: every particle set."""
@inline all_sets(particle_sets::Tuple) = map(Returns(true), particle_sets)

"""
    field_grid(grid, s)

Grid that particle set `s` reads from and scatters into: the grid itself for a
single-field grid, the field of the set for a MultiFieldGrid.
"""
@inline field_grid(grid::AbstractGrid, s) = grid

"""
    grid_reset!(grid)
Resets the grid for the next time step. Swaps the read and write states and
resets the write state to zero.
"""
function grid_reset!(grid::AbstractGrid)
    _not_implemented(:grid_reset!, grid)
end


# ---------------------------------------------------------------------------- #
#                                  Dense Grid                                  #
# ---------------------------------------------------------------------------- #
include("grids/dense_grid.jl")


# ---------------------------------------------------------------------------- #
#                                  Sparse Grid                                 #
# ---------------------------------------------------------------------------- #
include("grids/tile_keys.jl")
include("grids/tile_map.jl")
include("grids/sparse_grid.jl")


# ---------------------------------------------------------------------------- #
#                                  Grid Access                                 #
# ---------------------------------------------------------------------------- #
include("grids/grid_access.jl")


# ---------------------------------------------------------------------------- #
#                     Multi-field grid (one field per body)                    #
# ---------------------------------------------------------------------------- #
include("grids/multi_field_grid.jl")
