# ---------------------------------------------------------------------------- #
#                                   Geometry                                   #
# ---------------------------------------------------------------------------- #
# A shape only describes WHERE material is. Every shape implements
#
#   inside(shape, x)      -> Bool          x in world coordinates
#   bounds(shape)         -> (lo, hi)      axis aligned bounding box (world)
#   lattice_frame(shape)  -> (R, c, L)     frame of the particle lattice: rotation R
#                                          (columns = local axes), center c and the
#                                          size L of the shape along its local axes
#
# and ONE generic function, `generate_particles`, fills every shape with particles:
# a regular lattice in the frame (R, c), symmetric about c, keeping the points
# for which `inside` is true. A rotated box is therefore filled with a rotated
# lattice (no staircase surface), and a sphere is exactly symmetric about its
# center, whatever the grid.
#
# Shapes combine with the set operations of Base (constructive solid geometry):
#   a ∪ b  (union)       material where a OR b is
#   a ∩ b  (intersect)   material where a AND b are
#   setdiff(a, b)        material of a without b (holes, shells, cut-outs)
# A combination uses the lattice frame of its first shape, so a plate with a
# hole keeps the lattice of the plate.
#
# Triangle meshes from STL / OBJ files are shapes as well (src/setup/mesh.jl).
# ---------------------------------------------------------------------------- #
abstract type AbstractShape end

"""
    rotation_matrix(euler_angles) -> SMatrix{3, 3}

Rotation R_z(yaw) R_y(pitch) R_x(roll) for `euler_angles = (roll, pitch, yaw)` in radians.
"""
function rotation_matrix(euler_angles::SVector{3, T}) where {T}
    roll, pitch, yaw = euler_angles
    R_x = @SMatrix [1 0 0; 0 cos(roll) -sin(roll); 0 sin(roll) cos(roll)]
    R_y = @SMatrix [cos(pitch) 0 sin(pitch); 0 1 0; -sin(pitch) 0 cos(pitch)]
    R_z = @SMatrix [cos(yaw) -sin(yaw) 0; sin(yaw) cos(yaw) 0; 0 0 1]
    return SMatrix{3, 3, T, 9}(R_z * R_y * R_x)
end

"Floating point type of a shape (the type of its coordinates)."
shape_float_type(shape::AbstractShape) = eltype(first(bounds(shape)))

# world AABB of a box with half sizes `h` in the frame (R, c)
@inline _rotated_bounds(R, c, h) = (c - abs.(R) * h, c + abs.(R) * h)


# ---------------------------------------------------------------------------- #
#                                    Sphere                                    #
# ---------------------------------------------------------------------------- #
struct Sphere{T} <: AbstractShape
    radius::T
    center::SVector{3, T}
end

"""
    Sphere(; radius, center = (0, 0, 0))
"""
function Sphere(; radius::Real, center = (0, 0, 0))
    T = coordinate_type(radius, center)
    return Sphere{T}(T(radius), SVector{3, T}(center))
end

inside(s::Sphere, x) = sum(abs2, x - s.center) <= s.radius^2
bounds(s::Sphere) = (s.center .- s.radius, s.center .+ s.radius)
lattice_frame(s::Sphere{T}) where {T} = (one(SMatrix{3, 3, T, 9}), s.center, SVector{3, T}(2s.radius, 2s.radius, 2s.radius))


# ---------------------------------------------------------------------------- #
#                               Rectangular prism                              #
# ---------------------------------------------------------------------------- #
struct RectangularPrism{T} <: AbstractShape
    size::SVector{3, T}             # (width, height, depth) along the local axes
    center::SVector{3, T}
    rotation::SMatrix{3, 3, T, 9}   # columns: local axes in world coordinates
end

"""
    RectangularPrism(; width, height, depth, center = (0, 0, 0), euler_angles = (0, 0, 0))

Box with the edge lengths `width` (local x), `height` (local y), `depth` (local z),
rotated by `euler_angles = (roll, pitch, yaw)` (radians, see `rotation_matrix`).
"""
function RectangularPrism(; width::Real, height::Real, depth::Real, center = (0, 0, 0), euler_angles = (0, 0, 0))
    T = coordinate_type(width, height, depth, center, euler_angles)
    return RectangularPrism{T}(SVector{3, T}(width, height, depth), SVector{3, T}(center),
                               rotation_matrix(SVector{3, T}(euler_angles)))
end

inside(s::RectangularPrism, x) = all(abs.(s.rotation' * (x - s.center)) .<= s.size ./ 2)
bounds(s::RectangularPrism) = _rotated_bounds(s.rotation, s.center, s.size ./ 2)
lattice_frame(s::RectangularPrism) = (s.rotation, s.center, s.size)


# ---------------------------------------------------------------------------- #
#                                   Cylinder                                   #
# ---------------------------------------------------------------------------- #
struct Cylinder{T} <: AbstractShape
    radius::T
    height::T                       # along the local z axis
    center::SVector{3, T}
    rotation::SMatrix{3, 3, T, 9}
end

"""
    Cylinder(; radius, height, center = (0, 0, 0), euler_angles = (0, 0, 0))

Cylinder along the local z axis, rotated by `euler_angles = (roll, pitch, yaw)`.
"""
function Cylinder(; radius::Real, height::Real, center = (0, 0, 0), euler_angles = (0, 0, 0))
    T = coordinate_type(radius, height, center, euler_angles)
    return Cylinder{T}(T(radius), T(height), SVector{3, T}(center), rotation_matrix(SVector{3, T}(euler_angles)))
end

function inside(s::Cylinder, x)
    xl = s.rotation' * (x - s.center)
    return (xl[1]^2 + xl[2]^2 <= s.radius^2) & (abs(xl[3]) <= s.height / 2)
end
bounds(s::Cylinder) = _rotated_bounds(s.rotation, s.center, SVector(s.radius, s.radius, s.height / 2))
lattice_frame(s::Cylinder) = (s.rotation, s.center, SVector(2s.radius, 2s.radius, s.height))


# ---------------------------------------------------------------------------- #
#                        Constructive solid geometry (CSG)                     #
# ---------------------------------------------------------------------------- #
struct ShapeUnion{S <: Tuple} <: AbstractShape
    shapes::S
end
struct ShapeIntersection{S <: Tuple} <: AbstractShape
    shapes::S
end
struct ShapeDifference{A <: AbstractShape, B <: AbstractShape} <: AbstractShape
    shape::A
    removed::B
end

"""
    a ∪ b, union(a, b, ...)

Material wherever one of the shapes has material. Uses the lattice frame of `a`.
"""
Base.union(a::AbstractShape) = a
Base.union(a::AbstractShape, b::AbstractShape...) = ShapeUnion((a, b...))

"""
    a ∩ b, intersect(a, b, ...)

Material only where all shapes have material. Uses the lattice frame of `a`.
"""
Base.intersect(a::AbstractShape) = a
Base.intersect(a::AbstractShape, b::AbstractShape...) = ShapeIntersection((a, b...))

"""
    setdiff(a, b, ...)

Material of `a` without the material of `b, ...` (holes, shells, cut-outs).
Uses the lattice frame of `a`.
"""
Base.setdiff(a::AbstractShape, b::AbstractShape, c::AbstractShape...) = ShapeDifference(a, union(b, c...))

# recursion over the (heterogeneous) tuple: unrolled, no dynamic dispatch per point
_inside_any(::Tuple{}, x) = false
_inside_any(t::Tuple, x) = inside(first(t), x) || _inside_any(Base.tail(t), x)
_inside_all(::Tuple{}, x) = true
_inside_all(t::Tuple, x) = inside(first(t), x) && _inside_all(Base.tail(t), x)

inside(s::ShapeUnion, x)        = _inside_any(s.shapes, x)
inside(s::ShapeIntersection, x) = _inside_all(s.shapes, x)
inside(s::ShapeDifference, x)   = inside(s.shape, x) && !inside(s.removed, x)

function bounds(s::ShapeUnion)
    boxes = map(bounds, s.shapes)
    return reduce((a, b) -> min.(a, b), map(first, boxes)), reduce((a, b) -> max.(a, b), map(last, boxes))
end
function bounds(s::ShapeIntersection)
    boxes = map(bounds, s.shapes)
    return reduce((a, b) -> max.(a, b), map(first, boxes)), reduce((a, b) -> min.(a, b), map(last, boxes))
end
bounds(s::ShapeDifference) = bounds(s.shape)

lattice_frame(s::ShapeUnion)        = lattice_frame(first(s.shapes))
lattice_frame(s::ShapeIntersection) = lattice_frame(first(s.shapes))
lattice_frame(s::ShapeDifference)   = lattice_frame(s.shape)


# ---------------------------------------------------------------------------- #
#                              Particle generation                             #
# ---------------------------------------------------------------------------- #
"""
    generate_particles(shape, spacing) -> Vector{SVector{3, T}}

Positions of the particles inside `shape`: a lattice with the given `spacing` in
the frame of the shape (`lattice_frame`). Along a local axis on which the shape
has the size L, the lattice has the points `c ± spacing/2, c ± 3spacing/2, ...` if
`ceil(L / spacing)` is even and `c, c ± spacing, ...` if it is odd, so primitive
shapes are filled symmetrically and a box whose size is a multiple of the spacing
has its outermost particles half a spacing inside its faces.
"""
function generate_particles(shape::AbstractShape, spacing::Real)
    R, c, L = lattice_frame(shape)
    T  = eltype(c)
    s  = T(spacing)
    # lattice points across the shape; sizes that are a multiple of the spacing up to
    # rounding (0.4 / 0.02 = 20.000000000000004) count as that multiple
    n  = ceil.(Int, L ./ s .- T(1e-4))
    δ  = map(k -> iseven(k) ? T(0.5) : zero(T), n)           # lattice offset per axis

    # bounding box of the shape in the lattice frame -> range of lattice indices
    lo, hi = bounds(shape)
    lc = R' * ((lo + hi) / 2 - c)
    lh = abs.(R') * ((hi - lo) / 2)
    imin = floor.(Int, (lc - lh) ./ s .- δ)
    imax = ceil.(Int, (lc + lh) ./ s .- δ)

    positions = SVector{3, T}[]
    sizehint!(positions, prod(n))
    for i in imin[1]:imax[1], j in imin[2]:imax[2], k in imin[3]:imax[3]
        x = c + R * (s .* (SVector(i, j, k) .+ δ))
        inside(shape, x) && push!(positions, x)
    end
    return positions
end
