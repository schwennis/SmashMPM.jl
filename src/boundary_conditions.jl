abstract type AbstractBoundaryCondition end

"""
    apply_boundary_condition!(bc, grid, t)

Boundary conditions act on the write state after the kick. `t` is the time of the
grid (the particle positions of the last P2G); only time-dependent conditions
(e.g. a moving `Clamp`) use it. A new boundary condition implements this method for
a `SingleFieldGrid`; a MultiFieldGrid applies it field by field (every body sees it).
"""
function apply_boundary_condition!(bc::AbstractBoundaryCondition, grid::MultiFieldGrid, t)
    foreach(field -> apply_boundary_condition!(bc, field, t), grid.fields)
    return nothing
end

# The model stores a tuple: one after the other; where they overlap the last one wins
apply_boundary_condition!(bcs::Tuple, grid::AbstractGrid, t) =
    foreach(bc -> apply_boundary_condition!(bc, grid, t), bcs)

"""True if the boundary condition needs walls, i.e. a BoxDomain (checked by `build_mpm_model`)."""
needs_walls(::AbstractBoundaryCondition) = true


# ---------------------------------------------------------------------------- #
#                             No Boundary Condition                            #
# ---------------------------------------------------------------------------- #
"""
    NullBoundaryCondition()

Open boundaries: nothing happens at the faces of the domain.
"""
struct NullBoundaryCondition <: AbstractBoundaryCondition end

needs_walls(::NullBoundaryCondition) = false
apply_boundary_condition!(::NullBoundaryCondition, grid::SingleFieldGrid, t) = nothing


# ---------------------------------------------------------------------------- #
#                          No Slip Boundary Condition                          #
# ---------------------------------------------------------------------------- #
"""
    NoSlipBoundary()

Walls at the faces of the `BoxDomain`: every node outside the box gets zero
momentum. Parts of bodies that reach into a wall are clamped there.
"""
struct NoSlipBoundary <: AbstractBoundaryCondition end

@kernel function noslip_kernel!(g, ilo, ihi)
    I = @index(Global, Cartesian)
    i, j, k = node_index(g, I)
    is_wall = (i < ilo[1]) | (i > ihi[1]) | (j < ilo[2]) | (j > ihi[2]) | (k < ilo[3]) | (k > ihi[3])
    if is_wall
        set_momentum!(g, Tuple(I), zero(SVector{3, eltype(g.state.mass)}))
    end
end

function apply_boundary_condition!(::NoSlipBoundary, grid::SingleFieldGrid, t)
    ilo, ihi = free_nodes(grid.domain, grid.origin, grid.inv_dx)
    return launch_on_nodes!(noslip_kernel!, grid, ilo, ihi)
end
