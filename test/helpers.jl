# ---------------------------------------------------------------------------- #
#                         Shared helpers of the test suite                     #
# ---------------------------------------------------------------------------- #
const S  = SmashMPM
const V3 = SVector{3, Float64}
const M3 = SMatrix{3, 3, Float64, 9}
const I3 = one(M3)

"Largest relative deviation of `a` from `b` (max norm, safe for b ≈ 0)."
relerr(a, b) = maximum(abs, a .- b) / max(maximum(abs, b), eps(Float64))

"Allocated bytes of `f(args...)` after a warm-up call (inside a function, so no boxing of the result)."
function allocs(f, args...)
    f(args...)
    return @allocated f(args...)
end

"Run `n` time steps."
run!(model, n) = (for _ in 1:n; step!(model); end; model)

"Stand-in for a particle set that only carries positions (enough for `activate_tiles!`)."
position_set(pts::AbstractVector{<:SVector{3}}) =
    (particles = (pos = StructArray{eltype(pts)}((x = getindex.(pts, 1), y = getindex.(pts, 2),
                                                 z = getindex.(pts, 3))),),)


"""
    padded_box(origin, dx, N, pad)

BoxDomain of the nodes 1..N without `pad` wall nodes on every side.
"""
padded_box(origin, dx, N, pad) = BoxDomain(origin .+ pad * dx, origin .+ (N .- 1 .- pad) .* dx)

"""
    box_grid(G, n)

n³ grid (DenseGrid, or bounded SparseGrid with every tile of the box active)
with unit mass on every node of the write state, 2 wall nodes on every side.
"""
function box_grid(::Type{G}, n) where {G}
    N, dx, o = SVector(n, n, n), 0.5, V3(-1.0, 0.5, 2.0)
    dom = padded_box(o, dx, N, 2)
    G === DenseGrid && return (g = DenseGrid(dx, o, N, dom); g.state_write.mass .= 1; g)
    g = SparseGrid(dx, o, N, dom)
    nodes = vec([S.node_position(o, 1 / dx, Tuple(I)...) for I in CartesianIndices((n, n, n))])
    activate_tiles!(g, (position_set(nodes),), QuadraticSpline())
    g.state_write.mass .= 1
    return g
end


# ---------------------------------------------------------------------------- #
#                              Grid diagnostics                                #
# ---------------------------------------------------------------------------- #
"""
    foreach_node(f, grid)

Calls `f(x, m, p)` for every node of the READ state that carries mass
(x position, m mass, p momentum). Works for both grid types without converting
a SparseGrid to a dense box.
"""
function foreach_node(f, grid::DenseGrid)
    st = grid.state_read
    for I in CartesianIndices(st.mass)
        m = st.mass[I]
        m > 0 || continue
        f(S.node_position(grid.origin, grid.inv_dx, Tuple(I)...), m, st.momentum[I])
    end
    return nothing
end

function foreach_node(f, grid::SparseGrid)
    st = grid.state_read
    for t in 1:grid.n_active_read, l in 1:S.TILE_VOLUME
        m = st.mass[l, t]
        m > 0 || continue
        i, j, k = S.node_index(grid.map_read.tile_keys[t], l)
        f(S.node_position(grid.origin, grid.inv_dx, i, j, k), m, st.momentum[l, t])
    end
    return nothing
end

# MultiFieldGrid (contact): every field carries its own bodies, the totals are sums
foreach_node(f, grid::MultiFieldGrid) = foreach(field -> foreach_node(f, field), grid.fields)

"Total mass, momentum and angular momentum (about the origin) of the grid, in Float64."
function grid_totals(grid)
    acc = Ref((M = 0.0, P = zero(V3), L = zero(V3)))
    foreach_node(grid) do x, m, p
        x, p = V3(x), V3(p)
        a = acc[]
        acc[] = (M = a.M + m, P = a.P + p, L = a.L + cross(x, p))
    end
    return acc[]
end

"Mass-weighted center of all particles."
function center_of_mass(model)
    M, X = 0.0, zero(V3)
    for ps in model.particle_sets, (m, x) in zip(ps.particles.mass, ps.particles.pos)
        M += m
        X += m * V3(x)
    end
    return X / M
end

"Momentum of particle set i, with the particle velocities interpolated from its grid (field) by G2P."
function set_momentum(model, i)
    ps   = model.particle_sets[i]
    v, _ = S.extract_velocities(model.grid, ps, model.shapefunction, i)
    return sum(ps.particles.mass .* V3.(v))
end

"Particle positions of all sets, concatenated."
all_positions(model) = reduce(vcat, [V3.(collect(ps.particles.pos)) for ps in model.particle_sets])

"""
    set_grid_velocity!(grid::DenseGrid, v)

Overwrites the momentum of the read state with m_I v(x_I). APIC/PolyPIC
reproduce affine fields exactly, so the next G2P hands v(x_p) to the particles.
"""
function set_grid_velocity!(grid::DenseGrid, v)
    st = grid.state_read
    for I in CartesianIndices(st.mass)
        x = S.node_position(grid.origin, grid.inv_dx, Tuple(I)...)
        st.momentum[I] = st.mass[I] * v(x)
    end
    return grid
end


# ---------------------------------------------------------------------------- #
#                 Test material: pressureless dust with heat                   #
# ---------------------------------------------------------------------------- #
# σ = 0: the grid sees no internal forces, so every change of the kinetic
# energy is caused by the transfer. Colliding dust sticks together (perfectly
# inelastic), which makes it ideal for checking the heat bookkeeping.
struct HeatDust{T} <: SmashMPM.AbstractMaterial
    ρ::T
end
struct HeatDustState{T} <: SmashMPM.AbstractMaterialState
    e::T
end
SmashMPM.initial_material_state(::HeatDust{T}) where {T} = HeatDustState(zero(T))
SmashMPM.material_model(::HeatDust, st::HeatDustState, F, C::SMatrix{3, 3, T, 9}, V0, m, dt, dx) where {T} =
    (zero(SMatrix{3, 3, T, 9}), st)
SmashMPM.soundspeed(::HeatDust, st::HeatDustState) = zero(st.e)
SmashMPM.has_internal_energy(::HeatDust) = true
SmashMPM.internal_energy(::HeatDust, st::HeatDustState) = st.e
SmashMPM.add_heat(::HeatDust, st::HeatDustState, Δe) = HeatDustState(st.e + Δe)


# ---------------------------------------------------------------------------- #
#                                Material zoo                                  #
# ---------------------------------------------------------------------------- #
"Every material model / component combination that the type stability tests cover."
material_zoo(T) = (
    "NoMaterialModel"     => NoMaterialModel(),
    "LinearElastic"       => LinearElastic(ρ = T(1000), E = T(1e6), ν = T(0.3)),
    "NeoHookean"          => NeoHookean(ρ = T(1000), E = T(1e6), ν = T(0.3)),
    "Al hypo, Tillotson"  => Aluminum(T),
    "Al hyper, J2, q"     => Aluminum(T; elasticity = HyperElasticity, viscosity = BulkViscosity{T}(),
                                      plasticity = J2Plasticity(σ_y0 = T(2.76e8), H = T(6.8e8))),
    "Fe Murnaghan, GK"    => Iron(T; eos = MurnaghanEOS, damage = GradyKipp95Damage),
    "Basalt GK, q"        => Basalt(T; viscosity = BulkViscosity{T}()),
    "Basalt GK94, q"      => Basalt(T; damage = GradyKipp94Damage, viscosity = BulkViscosity{T}()),
    "Basalt Lundborg, GK94+shear" => Basalt(T; damage = (GradyKipp94Damage, ShearDamage), plasticity = LundborgPlasticity),
    "Basalt Collins, GK+shear, melt" => Basalt(T; damage = (GradyKipp95Damage, ShearDamage),
                                      plasticity = CollinsPlasticity(Y0 = T(1e5), Ym = T(1.5e9), μi = T(1.5), μd = T(0.8),
                                                                     Y0d = T(1e5), tensile_pressure_limit = T(1e6),
                                                                     e_melt = T(3.4e6))),
    "Nylon J2"            => Nylon(T),
)


# ---------------------------------------------------------------------------- #
#                                   Scenes                                     #
# ---------------------------------------------------------------------------- #
# The scenes run on a DenseGrid by default, which needs a BoxDomain (faces at
# multiples of dx, a few cells around the bodies); a SparseGrid runs open.
"Box around `colliding_blocks`."
const BLOCKS_BOX = BoxDomain((-1.1, -0.8, -0.8), (1.0, 0.9, 0.8))
"Box around `dust_collision`."
const DUST_BOX   = BoxDomain((-1.3, -1.0, -0.9), (1.2, 1.0, 0.9))
"Box around `single_block`."
const BLOCK_BOX  = BoxDomain((-0.8, -0.8, -0.8), (0.8, 0.8, 0.8))

"The box for a DenseGrid, open boundaries for a SparseGrid."
default_domain(grid_type, box) = grid_type <: DenseGrid ? box : OpenDomain()

"""
Two spinning elastic blocks of different density and stiffness that collide
(contact through the shared grid). Exercises every term of the transfer:
translation, rotation, deformation, multi-body nodes.
"""
function colliding_blocks(; grid_type = DenseGrid, transfer = APIC(), domain = default_domain(grid_type, BLOCKS_BOX),
                            T = Float64, boundary_conditions = NullBoundaryCondition(), contact = NoContact())
    soft = NeoHookean(ρ = T(1000), E = T(1e6), ν = T(0.3))
    hard = NeoHookean(ρ = T(2000), E = T(4e6), ν = T(0.25))
    a = Body(Part(RectangularPrism(width = T(0.4), height = T(0.4), depth = T(0.4),
                                   center = SVector{3, T}(-0.25, 0.03, 0)), soft);
             velocity = (2, 0, 0.1), angular_velocity = (0, 1, 3))
    b = Body(Part(RectangularPrism(width = T(0.3), height = T(0.3), depth = T(0.3),
                                   center = SVector{3, T}(0.25, -0.05, 0.02)), hard);
             velocity = (-1, 0.2, 0), angular_velocity = (2, 0, -1))
    setup = SimulationSetup(dx = T(0.1), t_max = T(10), dt_max = T(1e-3), grid_type = grid_type,
                            transfer = transfer, domain = domain, boundary_conditions = boundary_conditions,
                            contact = contact)
    # heating = true only exercises the heat code path here; NeoHookean has no
    # internal energy to store it, which build_mpm_model rightly warns about
    return with_logger(NullLogger()) do
        build_mpm_model((a, b), setup)
    end
end

"Two colliding blocks of pressureless dust (perfectly inelastic, see HeatDust)."
function dust_collision(; grid_type = DenseGrid, transfer = APIC(), T = Float64, contact = NoContact())
    mat = HeatDust(T(1000))
    a = RectangularPrism(width = T(0.5), height = T(0.5), depth = T(0.4), center = SVector{3, T}(-0.3, 0.05, 0))
    b = RectangularPrism(width = T(0.4), height = T(0.4), depth = T(0.4), center = SVector{3, T}(0.27, -0.05, 0.02))
    bodies = (Body(Part(a, mat); velocity = (1, 0.1, 0), angular_velocity = (0, 0, 2)),
              Body(Part(b, mat); velocity = (-1.5, 0, 0.2), angular_velocity = (1, 0, 0)))
    setup = SimulationSetup(dx = T(0.1), t_max = T(10), domain = default_domain(grid_type, DUST_BOX),
                            dt_max = T(0.01), grid_type = grid_type, transfer = transfer, contact = contact)
    return build_mpm_model(bodies, setup)
end

"Head-on impact of two aluminium cubes at 2 × 300 m/s (Tillotson, hypoelastic)."
function al_impact(; transfer = APIC(), cfl = 0.4, grid_type = SparseGrid, T = Float64)
    a = RectangularPrism(width = T(2e-3), height = T(2e-3), depth = T(2e-3), center = SVector{3, T}(-1.2e-3, 0, 0))
    b = RectangularPrism(width = T(2e-3), height = T(2e-3), depth = T(2e-3), center = SVector{3, T}(1.2e-3, 0, 0))
    bodies = (Body(Part(a, Aluminum(T)); velocity = (300, 0, 0)),
              Body(Part(b, Aluminum(T)); velocity = (-300, 0, 0)))
    setup = SimulationSetup(dx = T(2.5e-4), t_max = T(1), dt_max = T(1e-6), cfl_number = T(cfl),
                            domain = default_domain(grid_type, BoxDomain((-5e-3, -3e-3, -3e-3), (5e-3, 3e-3, 3e-3))),
                            grid_type = grid_type, transfer = transfer)
    return build_mpm_model(bodies, setup)
end

"Single elastic block, optionally under an external force."
function single_block(; grid_type = DenseGrid, v0 = zero(V3), ω = zero(V3), T = Float64,
                        external_force = NoExternalForce(), t_max = 1.0, transfer = APIC(),
                        material = NeoHookean(ρ = T(1000), E = T(1e6), ν = T(0.3)),
                        dx = 0.1, cfl = 0.4, edge = 0.4)
    shape = RectangularPrism(width = T(edge), height = T(edge), depth = T(edge))
    body  = Body(Part(shape, material); velocity = v0, angular_velocity = ω)
    setup = SimulationSetup(dx = T(dx), t_max = T(t_max), dt_max = T(1), cfl_number = T(cfl),
                            domain = default_domain(grid_type, BLOCK_BOX), grid_type = grid_type,
                            external_force = external_force, transfer = transfer)
    return build_mpm_model((body,), setup)
end