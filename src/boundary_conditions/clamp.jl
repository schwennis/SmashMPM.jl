# ---------------------------------------------------------------------------- #
#                                     Clamp                                    #
# ---------------------------------------------------------------------------- #
# Clamped region: every grid node inside a shape gets a prescribed velocity.
#
#   Clamp(shape)                    fixed support (clamped edge of a plate)
#   Clamp(shape; velocity = v)      grip of a tensile test, moves with v
#
# The momentum is overwritten after the kick, p_I = m_I v, so the next G2P reads
# exactly v there: a particle whose whole stencil lies in the clamp moves as a
# rigid body and keeps its F. Nothing is added to the particle kernels, and on a
# MultiFieldGrid every field (body, crack side, dust) sees the clamp.
#
# Choosing the shape:
#   - It has to contain ALL nodes the clamped part writes to, i.e. it must stick
#     out of the material by more than 1.5 dx where the material ends. Nodes
#     beside the clamp that carry mass stay free and the part creeps out.
#   - The material should reach at least 2 dx into the clamp.
#   - Faces between two node planes (multiples of dx) are robust; whether a node
#     exactly on a face is inside depends on rounding.
# The clamp is a rigid obstacle for everything that reaches it (e.g. debris).
# ---------------------------------------------------------------------------- #
"""
    Clamp(shape; velocity = (0, 0, 0), components = (true, true, true))

Nodes inside `shape` move with the constant `velocity`; the shape moves along
(position at time t: shape + velocity * t). `components` selects the velocity
components that are prescribed, the others stay free, e.g. `(true, false, false)`
for a grip along x that allows lateral contraction.

`shape` is any primitive shape or set operation of them (no `TriangleMesh`).
Works with every domain. Several clamps: a tuple, `boundary_conditions = (Clamp(a), Clamp(b))`.

```julia
# edges of a plate: a block without its inner part
frame = setdiff(RectangularPrism(width = 3e-3, height = 60e-3, depth = 60e-3),
                RectangularPrism(width = 4e-3, height = 48e-3, depth = 48e-3))
setup = SimulationSetup(dx = 0.25e-3, t_max = 1e-5, boundary_conditions = Clamp(frame))
```
"""
struct Clamp{S <: AbstractShape, T} <: AbstractBoundaryCondition
    shape::S
    velocity::SVector{3, T}
    components::SVector{3, Bool}
end

function Clamp(shape::AbstractShape; velocity = (0, 0, 0), components = (true, true, true))
    # the shape is evaluated inside the kernel, so it must be a plain value on the GPU
    isbits(shape) || throw(ArgumentError("Clamp: the shape is evaluated on the device, use primitive shapes " *
                                         "and set operations of them (no TriangleMesh)"))
    T = shape_float_type(shape)
    return Clamp(shape, SVector{3, T}(velocity), SVector{3, Bool}(components))
end

needs_walls(::Clamp) = false

@kernel function clamp_kernel!(g, shape, shift, velocity, components, origin, inv_dx)
    I   = @index(Global, Cartesian)
    idx = Tuple(I)
    m   = node_mass(g, idx)
    if m > zero(m)
        i, j, k = node_index(g, I)
        # node position in the frame that moves with the clamp
        if inside(shape, node_position(origin, inv_dx, i, j, k) - shift)
            set_momentum!(g, idx, ifelse.(components, m * velocity, node_momentum(g, idx)))
        end
    end
end

function apply_boundary_condition!(c::Clamp, grid::SingleFieldGrid, t)
    T = typeof(grid.inv_dx)
    v = SVector{3, T}(c.velocity)
    return launch_on_nodes!(clamp_kernel!, grid, c.shape, v * T(t), v, c.components, grid.origin, grid.inv_dx)
end
