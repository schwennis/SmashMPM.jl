# ---------------------------------------------------------------------------- #
#                                    Domains                                   #
# ---------------------------------------------------------------------------- #
# The domain is the physical region of the simulation:
#
#   OpenDomain()          unbounded (open boundaries). Needs a SparseGrid.
#   BoxDomain(lo, hi)     the box lo ≤ x ≤ hi (in m). Walls (NoSlipBoundary) are
#                         its faces: every node outside the box is a wall node.
#                         Without walls particles may leave the box, but the
#                         grid ends a few nodes behind the faces (DenseGrid) /
#                         at the faces' ghost nodes (SparseGrid).
#
# Node lattice: the nodes always lie at integer multiples of dx (x = k dx, for
# every grid type and domain), so bodies placed at the same coordinates see the
# same nodes on every grid, and box faces at multiples of dx are node planes.
# A grid holds the box plus `ghost_nodes(spline)` nodes on every side, and the
# whole initial particle cloud plus ghost nodes (e.g. clamped parts reaching
# into the walls). The grid stores its domain, so the boundary conditions know
# where the walls are.
# ---------------------------------------------------------------------------- #
abstract type AbstractDomain end

"""
    OpenDomain()

Unbounded domain (open boundary conditions). Needs a `SparseGrid`.
"""
struct OpenDomain <: AbstractDomain end

"""
    BoxDomain(lo, hi)

Box `lo ≤ x ≤ hi` (corners in m). With `NoSlipBoundary` its faces are walls.
Faces at integer multiples of `dx` coincide with node planes.
"""
struct BoxDomain{T} <: AbstractDomain
    lo::SVector{3, T}
    hi::SVector{3, T}
    function BoxDomain{T}(lo, hi) where {T}
        l, h = SVector{3, T}(lo), SVector{3, T}(hi)
        all(l .< h) || throw(ArgumentError("BoxDomain: lo must be smaller than hi, got $l and $h"))
        return new{T}(l, h)
    end
end
BoxDomain(lo, hi) = BoxDomain{coordinate_type(lo, hi)}(lo, hi)

"The domain in precision T."
domain_to(::Type{T}, d::OpenDomain) where {T} = d
domain_to(::Type{T}, d::BoxDomain) where {T} = BoxDomain{T}(d.lo, d.hi)


# ---------------------------------------------------------------------------- #
#                            Grid nodes of a domain                            #
# ---------------------------------------------------------------------------- #
"Nodes around a particle that a stencil (+ activation margin) can reach."
ghost_nodes(::QuadraticSpline) = 1 + ACTIVATION_MARGIN

# relative tolerance (in units of dx) for box faces that lie on a node plane
const FACE_TOL = 1e-3

"""
    grid_nodes(domain, dx, pmin, pmax, spline) -> (origin, N)

Node lattice of a grid for the domain and the initial particles in the box
`pmin..pmax`: `origin` is the position of node (1, 1, 1), always an integer
multiple of dx; `N` the number of nodes per axis (`nothing`: unbounded).
"""
function grid_nodes(::OpenDomain, dx::T, pmin::SVector{3, T}, pmax::SVector{3, T}, spline) where {T}
    k_lo = floor.(Int, pmin ./ dx) .- ghost_nodes(spline)
    return T.(k_lo) .* dx, nothing
end

function grid_nodes(d::BoxDomain{T}, dx::T, pmin::SVector{3, T}, pmax::SVector{3, T}, spline) where {T}
    g = ghost_nodes(spline)
    k_lo = min.(floor.(Int, d.lo ./ dx .+ T(FACE_TOL)), floor.(Int, pmin ./ dx)) .- g
    k_hi = max.(ceil.(Int, d.hi ./ dx .- T(FACE_TOL)), ceil.(Int, pmax ./ dx)) .+ g
    return T.(k_lo) .* dx, SVector{3, Int}(k_hi .- k_lo .+ 1)
end

"""
    free_nodes(domain, origin, inv_dx) -> (ilo, ihi)

Node indices of the first and last node inside the box (per axis); every
other node is a wall node.
"""
function free_nodes(d::BoxDomain, origin, inv_dx)
    ilo = ceil.(Int, (d.lo .- origin) .* inv_dx .- FACE_TOL) .+ 1
    ihi = floor.(Int, (d.hi .- origin) .* inv_dx .+ FACE_TOL) .+ 1
    return SVector{3, Int}(ilo), SVector{3, Int}(ihi)
end
free_nodes(::OpenDomain, origin, inv_dx) =
    throw(ArgumentError("walls need a BoxDomain, the grid has an OpenDomain"))


# ---------------------------------------------------------------------------- #
#                         Index bounds of a bounded grid                       #
# ---------------------------------------------------------------------------- #
# Internal: the node indices a grid can hold. `nothing` for an unbounded
# SparseGrid; a DenseGrid always holds the nodes 1..size of its arrays.
"""Index bounds lo..hi (inclusive) of the nodes of a bounded SparseGrid."""
struct IndexBox
    lo::SVector{3, Int}
    hi::SVector{3, Int}
end
IndexBox(N::SVector{3, Int}) = IndexBox(SVector(1, 1, 1), N)

index_box(::Nothing) = nothing
index_box(N::SVector{3, Int}) = IndexBox(N)

@inline in_box(::Nothing, i, j, k) = true
@inline in_box(b::IndexBox, i, j, k) =
    (b.lo[1] <= i <= b.hi[1]) & (b.lo[2] <= j <= b.hi[2]) & (b.lo[3] <= k <= b.hi[3])

"""Clip a node range [lo, hi] to the index box."""
@inline clip_range(::Nothing, lo, hi) = (lo, hi)
@inline clip_range(b::IndexBox, lo, hi) = (max.(lo, b.lo), min.(hi, b.hi))
