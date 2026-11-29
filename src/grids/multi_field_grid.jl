# ---------------------------------------------------------------------------- #
#                               Multi-field grid                               #
# ---------------------------------------------------------------------------- #
# Multi-velocity field grid for contact (Bardenhagen et al. 2000).
#
# Every contact body (= field) gets its own grid of the same type, with the same
# origin and node spacing, so node (i, j, k) is the same point in every field.
# A particle set only reads from and scatters into the field of its body, so
# bodies of different fields no longer stick together through shared nodes;
# the contact algorithm (src/contact.jl) couples the fields node by node.
#
#   fields[f]           DenseGrid or SparseGrid of field f (all of the same type)
#   mass_gradient[f]    only for ParticleMassGradient normals: ∇m_I = Σ_p m_p ∇N_I(x_p)
#                       of field f, written by the P2G next to the mass
#                       (scatter_contact!). Write only (one buffer per field),
#                       same layout as fields[f].state_write. `nothing` otherwise
#                       (default SplineMassGradient): then the P2G of a field is
#                       exactly the single-grid P2G.
#   set_field[s]        field of particle set s (FractureContact: its base field)
#   fracture            per-particle field choice of FractureContact (masks,
#                       damage buffers; src/contact/fracture_fields.jl), else nothing
#
# Every grid operation (kick, external forces, boundary conditions, reset, heat
# bookkeeping) runs field by field with the unchanged single-grid code. The
# particle kernels see one field at a time through the usual grid access
# interface (read_access(grid, s) / write_access(grid, s)); with mass gradient
# buffers the write access of a field carries them as contact data.
#
# The fields are independent grids. Everything that works on one grid (tile
# layout, domain decomposition over several GPUs, ...) applies to every field
# unchanged; the contact itself only couples nodes with the same index.
#
# Memory: a DenseGrid field covers the whole box, i.e. N_fields x the memory of
# one DenseGrid. SparseGrid fields only hold the tiles of their own bodies.
# ---------------------------------------------------------------------------- #
mutable struct MultiFieldGrid{T, N, G <: AbstractGrid, A, F <: Tuple, FR} <: AbstractGrid
    fields::NTuple{N, G}        # one grid per field
    mass_gradient::A            # NTuple{N, StructArray{SVector{3, T}}} (write state layout) or nothing
    set_field::F                # NTuple{n_sets, Int}: field of every particle set
    fracture::FR                # FractureFields (per-particle fields) or nothing

    origin::SVector{3, T}       # common to all fields
    inv_dx::T
end

"""
    MultiFieldGrid(fields, set_field; mass_gradient = false, fracture = nothing)

Multi-field grid of the grids `fields` (same type, origin and node spacing).
`set_field[s]` is the field that particle set `s` belongs to. With
`mass_gradient = true` the P2G also scatters the mass gradient of every field
(needed for `ParticleMassGradient` normals). `fracture`: state of the
per-particle field choice of `FractureContact` (built by `build_mpm_model`).
"""
function MultiFieldGrid(fields::NTuple{N, G}, set_field::NTuple{NS, Int};
                        mass_gradient::Bool = false, fracture = nothing) where {N, G <: AbstractGrid, NS}
    g1 = first(fields)
    all(f -> f.origin == g1.origin && f.inv_dx == g1.inv_dx, fields) ||
        error("MultiFieldGrid: all fields need the same origin and node spacing")
    all(f -> 1 <= f <= N, set_field) || error("MultiFieldGrid: field indices must be in 1:$N, got $set_field")
    grads = mass_gradient ? map(_allocate_gradient, fields) : nothing
    return MultiFieldGrid(fields, grads, set_field, fracture, g1.origin, g1.inv_dx)
end

n_fields(::MultiFieldGrid{T, N}) where {T, N} = N

@inline field_grid(grid::MultiFieldGrid, s) = grid.fields[grid.set_field[s]]

"""Selection flags (one per particle set) of the sets that belong to field `f`."""
@inline field_sets(grid::MultiFieldGrid, f) = map(==(f), grid.set_field)


# ---------------------------------------------------------------------------- #
#                       Mass gradient (contact data of the P2G)                #
# ---------------------------------------------------------------------------- #
"""
Contact data of the write access of one field: the mass gradient
∇m_I = Σ_p m_p ∇N_I(x_p) of the body. The P2G uses the APIC gradient
∇N_I(x_p) = N_I M⁻¹ (x_I - x_p), the same one as for the internal forces.
∇m_I points from the body to the node, i.e. outwards at the surface.
"""
struct MassGradient{A}
    grad::A                     # StructArray{SVector{3, T}}, layout of the field state
end
Adapt.@adapt_structure MassGradient

@inline function _scatter_contact!(c::MassGradient, idx, m_grad)
    atomic_add!(c.grad.x, idx, m_grad[1])
    atomic_add!(c.grad.y, idx, m_grad[2])
    atomic_add!(c.grad.z, idx, m_grad[3])
    return nothing
end

function _allocate_gradient(grid::AbstractGrid)
    T       = eltype(grid.state_write.mass)
    backend = KernelAbstractions.get_backend(grid.state_write.mass)
    dims    = size(grid.state_write.mass)
    new_field() = _to_backend(backend, zeros(T, dims))
    return StructArray{SVector{3, T}}((x = new_field(), y = new_field(), z = new_field()))
end

# Zero the part of the gradient that the last P2G has written (before the swap).
# Invariant: at the start of every step the whole gradient buffer is zero.
function _clear_gradient!(grad, ::DenseGrid)
    fill!(grad.x, 0); fill!(grad.y, 0); fill!(grad.z, 0)
    return nothing
end
function _clear_gradient!(grad, field::SparseGrid)
    used = 1:field.n_active_write
    fill!(view(grad.x, :, used), 0); fill!(view(grad.y, :, used), 0); fill!(view(grad.z, :, used), 0)
    return nothing
end

# A SparseGrid field may have grown its write pool in activate_tiles!: the
# gradient buffer must cover it (new buffers are zero). Never shrinks.
_fit_gradient(grad, ::DenseGrid) = grad
_fit_gradient(grad, field::SparseGrid) =
    size(grad.x, 2) >= pool_tiles(field) ? grad : _allocate_gradient(field)

_fit_gradients!(grid::MultiFieldGrid) = (grid.mass_gradient = _fit_gradients(grid.mass_gradient, grid.fields); nothing)
_fit_gradients(grads::Tuple, fields) = map(_fit_gradient, grads, fields)
_fit_gradients(::Nothing, fields)    = nothing

_clear_gradients!(grads::Tuple, fields) = foreach(_clear_gradient!, grads, fields)
_clear_gradients!(::Nothing, fields)    = nothing


# ---------------------------------------------------------------------------- #
#                                 Grid access                                  #
# ---------------------------------------------------------------------------- #
read_access(g::MultiFieldGrid, s)  = _read_access(g, g.fracture, s)
write_access(g::MultiFieldGrid, s) = _write_access(g, g.fracture, s)

# one fixed field per set (fracture: see src/contact/fracture_fields.jl)
_read_access(g::MultiFieldGrid, ::Nothing, s) = read_access(field_grid(g, s))
function _write_access(g::MultiFieldGrid, ::Nothing, s)
    f = g.set_field[s]
    return _field_write_access(g.fields[f], g.mass_gradient, f)
end

# the initial P2G (no damage yet) always goes into the (base) field of the set
initial_write_access(g::MultiFieldGrid, s) = (f = g.set_field[s]; _field_write_access(g.fields[f], g.mass_gradient, f))
_field_write_access(field, grads::Tuple, f) = with_contact(write_access(field), MassGradient(grads[f]))
_field_write_access(field, ::Nothing, f)    = write_access(field)       # plain P2G

check_stencil(g::MultiFieldGrid, spline) = foreach(f -> check_stencil(f, spline), g.fields)


# ---------------------------------------------------------------------------- #
#                       Grid interface (field by field)                        #
# ---------------------------------------------------------------------------- #
function grid_reset!(grid::MultiFieldGrid)
    _clear_gradients!(grid.mass_gradient, grid.fields)
    foreach(grid_reset!, grid.fields)
    _reset_fracture!(grid.fracture, grid)
    return nothing
end
_reset_fracture!(::Nothing, grid) = nothing

"""
    grid_reset!(grid::MultiFieldGrid, particle_sets, spline)

Resets every field; a SparseGrid field activates the tiles of its own particle
sets only.
"""
function grid_reset!(grid::MultiFieldGrid, particle_sets, spline, selected = all_sets(particle_sets))
    return _grid_reset!(grid, grid.fracture, particle_sets, spline, selected)
end

function _grid_reset!(grid::MultiFieldGrid, ::Nothing, particle_sets, spline, selected)
    _clear_gradients!(grid.mass_gradient, grid.fields)
    foreach(grid.fields, tuple_indices(grid.fields)) do field, f
        grid_reset!(field, particle_sets, spline, map(&, field_sets(grid, f), selected))
    end
    _fit_gradients!(grid)
    return nothing
end

function grid_kick!(grid::MultiFieldGrid, dt_kick)
    foreach(field -> grid_kick!(field, dt_kick), grid.fields)
    return nothing
end
