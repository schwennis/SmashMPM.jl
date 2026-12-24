# ============================================================================ #
#                               EXTERNAL FORCES                                #
# ============================================================================ #
# External forces are added to the nodal force of the write state after the P2G.
# Body forces act on the mass of every field of a MultiFieldGrid.

abstract type AbstractExternalForce end

"""Called once by `build_mpm_model`, for forces that allocate data of the size of the grid."""
init_external_force(force::AbstractExternalForce, grid) = force

"""Position of the global node (i, j, k)."""
@inline function node_position(origin::SVector{3, T}, inv_dx::T, i, j, k) where {T}
    dx = one(T) / inv_dx
    return SVector{3, T}(origin[1] + dx * (i - 1),
                         origin[2] + dx * (j - 1),
                         origin[3] + dx * (k - 1))
end

function apply_external_forces!(force::AbstractExternalForce, grid::MultiFieldGrid, dt::Real)
    foreach(field -> apply_external_forces!(force, field, dt), grid.fields)
    return nothing
end

# The model stores a tuple: the forces add up. Each one gets the whole grid (FFTSelfGravity needs the mass
# of all fields of a MultiFieldGrid at once).
apply_external_forces!(forces::Tuple, grid::AbstractGrid, dt::Real) =
    foreach(f -> apply_external_forces!(f, grid, dt), forces)


# ---------------------------------------------------------------------------- #
#                               No External Force                              #
# ---------------------------------------------------------------------------- #
struct NoExternalForce <: AbstractExternalForce end

apply_external_forces!(::NoExternalForce, grid::SingleFieldGrid, dt::Real) = nothing


# ---------------------------------------------------------------------------- #
#                              Acceleration fields                             #
# ---------------------------------------------------------------------------- #
"""
    ConstantGravity(g)

Uniform acceleration `g` (a 3-vector), e.g. `ConstantGravity((0, 0, -9.81))`.
"""
struct ConstantGravity{T} <: AbstractExternalForce
    g::SVector{3, T}
end
ConstantGravity(g) = ConstantGravity(SVector{3, coordinate_type(g)}(g))

"""
    AccelerationField(a)

Acceleration `a(x)` (force per unit mass, a 3-vector) at the node position `x`.
`a` must be callable on the device (a plain function or a closure over
isbits values, e.g. numbers and SVectors), for example a central mass:

    AccelerationField(x -> -G * M * (x - c) / norm(x - c)^3)
"""
struct AccelerationField{F} <: AbstractExternalForce
    a::F
end

@inline acceleration(f::ConstantGravity, x) = f.g
@inline acceleration(f::AccelerationField, x) = f.a(x)

@kernel function acceleration_kernel!(g, force, origin, inv_dx)
    I   = @index(Global, Cartesian)
    idx = Tuple(I)
    m   = node_mass(g, idx)
    if m > eps(typeof(m))
        i, j, k = node_index(g, I)
        add_force!(g, idx, m * acceleration(force, node_position(origin, inv_dx, i, j, k)))
    end
end

apply_external_forces!(force::Union{ConstantGravity, AccelerationField}, grid::SingleFieldGrid, dt::Real) =
    launch_on_nodes!(acceleration_kernel!, grid, force, grid.origin, grid.inv_dx)


include("selfgravity/self_gravity.jl")
