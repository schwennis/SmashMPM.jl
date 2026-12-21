# ---------------------------------------------------------------------------- #
#                                  Dense Grid                                  #
# ---------------------------------------------------------------------------- #
mutable struct DenseGrid{T, S <: AbstractArray, D <: AbstractDomain} <: AbstractGrid
    state_read::S           # StructArray of GridNodes (from previous time step)
    state_write::S          # StructArray of GridNodes (for current time step)

    domain::D               # physical domain (walls of the boundary conditions)

    origin::SVector{3, T}   # position of node (1, 1, 1)
    inv_dx::T               # 1 / node spacing
end


function _allocate_grid_state(backend, ::Type{T}, dims::Tuple) where {T}
    new_field() = _to_backend(backend, zeros(T, dims))
    # momentum and force as StructArrays of SVectors: components via .x, .y, .z
    momentum = StructArray{SVector{3, T}}((x = new_field(), y = new_field(), z = new_field()))
    force    = StructArray{SVector{3, T}}((x = new_field(), y = new_field(), z = new_field()))
    return StructArray{GridNode{T}}((mass = new_field(), momentum = momentum, force = force, e_mix = new_field()))
end

"""
    DenseGrid(dx, origin, N, domain; backend = CPU())

Dense grid of N[1] × N[2] × N[3] nodes, node (1, 1, 1) at `origin`.
`build_mpm_model` chooses `origin` and `N` from the domain (`grid_nodes`).
"""
function DenseGrid(dx::T, origin::SVector{3, T}, N::SVector{3, Int}, domain::AbstractDomain;
                   backend = CPU()) where {T}
    state_read  = _allocate_grid_state(backend, T, Tuple(N))
    state_write = _allocate_grid_state(backend, T, Tuple(N))
    return DenseGrid(state_read, state_write, domain_to(T, domain), origin, one(T) / dx)
end
DenseGrid(dx, origin, ::Nothing, ::OpenDomain; kw...) =
    throw(ArgumentError("a DenseGrid needs a BoxDomain (use a SparseGrid for an OpenDomain)"))

"""Arrays of the write state that hold data (DenseGrid: all of them)."""
@inline active_view(grid::DenseGrid, field) = field
