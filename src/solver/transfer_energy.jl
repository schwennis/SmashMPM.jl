# ---------------------------------------------------------------------------- #
#                     Transfer energy bookkeeping (host side)                  #
# ---------------------------------------------------------------------------- #
# See the section "Heat bookkeeping" in src/transfer.jl.

"""
Mixing loss of one node relative to the reference velocity u (read velocity of
the node): ΔE = Σ_p ½ m_p w |v_pI - u|² - ½ m |v̄ - u|², v̄ = p/m. This equals
Σ_p ½ m_p w |v_pI|² - ½ |p|²/m for every u, but does not cancel at high speed.
"""
@inline function _node_mixing_loss(e_dep::T, m::T, px::T, py::T, pz::T,
                                   m_r::T, prx::T, pry::T, prz::T) where {T}
    cut = sqrt(floatmin(T))
    m > cut || return zero(T)
    u  = m_r > cut ? SVector{3, T}(prx, pry, prz) / m_r : zero(SVector{3, T})
    dv = SVector{3, T}(px, py, pz) / m - u
    return e_dep - T(0.5) * m * dot(dv, dv)
end

"""
    mixing_loss!(transfer, grid)

Converts the deposited particle energy in `grid.state_write.e_mix` into the P2G
mixing loss of every node, ΔE_I = Σ_p ½ m_p w |v_pI - u_I|² - ½ m_I |v̄_I - u_I|²
with the reference velocity u_I of the node in the READ state (the same one the
P2G used, see `reference_velocity`).
Must be called right after the P2G, before forces are kicked into the momentum
and before the grid swap. Does nothing without heating.
"""
mixing_loss!(transfer::AbstractTransfer, grid::AbstractGrid) =
    transfer_heating(transfer) ? _mixing_loss!(grid) : nothing

# One thread per node of the write state; the read node with the same index holds
# the reference velocity (node not present in the read state: u = 0)
@kernel function mixing_loss_kernel!(w, r)
    I   = @index(Global, Cartesian)
    idx = Tuple(I)
    T   = eltype(w.state.mass)
    i, j, k = node_index(w, I)
    ridx, ok = lookup_node(r, i, j, k)
    m_r = ok ? node_mass(r, ridx) : zero(T)
    p_r = ok ? node_momentum(r, ridx) : zero(SVector{3, T})
    p   = node_momentum(w, idx)
    w.state.e_mix[idx...] = _node_mixing_loss(node_e_mix(w, idx), node_mass(w, idx), p[1], p[2], p[3],
                                              m_r, p_r[1], p_r[2], p_r[3])
end

_mixing_loss!(grid::SingleFieldGrid) = launch_on_nodes!(mixing_loss_kernel!, grid, read_access(grid))

# MultiFieldGrid: mixing happens only inside a field (the bodies of different
# fields never share a node value); the contact adds its own loss afterwards.
_mixing_loss!(grid::MultiFieldGrid) = (foreach(_mixing_loss!, grid.fields); nothing)


# ---------------------------------------------------------------------------- #
#                                 Energy budget                                #
# ---------------------------------------------------------------------------- #
@inline function _node_kinetic(m::T, px::T, py::T, pz::T) where {T}
    m > sqrt(floatmin(T)) || return zero(T)
    return T(0.5) * (px * px + py * py + pz * pz) / m
end

# Read state of the grid (= state after the last step incl. kick and BCs)
_read_fields(grid::DenseGrid) = grid.state_read
function _read_fields(grid::SparseGrid)
    s = grid.state_read
    n = grid.n_active_read
    v(f) = view(f, :, 1:n)
    return (mass = v(s.mass), momentum = (x = v(s.momentum.x), y = v(s.momentum.y), z = v(s.momentum.z)),
            e_mix = v(s.e_mix))
end

"""Kinetic energy Σ_I ½ |p_I|² / m_I and pending heat Σ_I e_mix of the read state."""
function _grid_energy(grid::AbstractGrid)
    T = typeof(grid.inv_dx)
    g = _read_fields(grid)
    kinetic = sum(_node_kinetic.(g.mass, g.momentum.x, g.momentum.y, g.momentum.z); init=zero(T))
    pending = sum(g.e_mix; init=zero(T))
    return kinetic, pending
end

# MultiFieldGrid: every field carries the kinetic energy of its own bodies
function _grid_energy(grid::MultiFieldGrid{T}) where {T}
    kinetic, pending = zero(T), zero(T)
    for field in grid.fields
        k, p = _grid_energy(field)
        kinetic += k
        pending += p
    end
    return kinetic, pending
end

"""
    energy_budget(model) -> (kinetic, internal, elastic, pending, total)

- `kinetic`:  kinetic energy of the grid, Σ_I ½ |p_I|² / m_I (read state)
- `internal`: Σ_p m_p e_p of all materials with an internal energy
              (SolidMaterial: specific internal energy e, incl. the volume work)
- `elastic`:  Σ_p V0_p W_p, stored elastic energy (`strain_energy`; SolidMaterial:
              shear part only, the volumetric part is in e)
- `pending`:  mixing loss of the last P2G (and the contact loss of the last step)
              that the next G2P books as heat (only non-zero with `heating = true`)
- `total`:    sum of all four

With `heating = true` the transfer itself conserves `total` up to rounding; the
remaining change comes from the time integration (leapfrog fluctuation, mainly at
contacts), the artificial viscosity and the boundary conditions.

`kinetic` is the energy of the kicked read state, half a step off the particle
energies. While kinetic energy is converted fast (e.g. a stiff impact), `total`
therefore fluctuates by O(dt): stressed cubes overshoot by 3 % at CFL 0.4 and
0.5 % at CFL 0.1 (diagnostics/heating_energy_timestep.jl). Compare totals at
the same CFL number, or after the conversion.
On a MultiFieldGrid the sums run over all fields.
Diagnostic only (one reduction per field), not meant for every time step.
"""
function energy_budget(model::MPMModel{T}) where {T}
    kinetic, pending = _grid_energy(model.grid)

    internal = zero(T)
    elastic  = zero(T)
    for ps in model.particle_sets
        mat = ps.material
        p   = ps.particles
        if has_internal_energy(mat)
            internal += sum(p.mass .* internal_energy.(Ref(mat), p.mat_state); init=zero(T))
        end
        elastic += sum(p.V0 .* strain_energy.(Ref(mat), p.mat_state, p.F); init=zero(T))
    end
    return (kinetic = kinetic, internal = internal, elastic = elastic, pending = pending,
            total = kinetic + internal + elastic + pending)
end