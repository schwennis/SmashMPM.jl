# ---------------------------------------------------------------------------- #
#                               Simulation setup                               #
# ---------------------------------------------------------------------------- #
"""
    SimulationSetup(; dx, t_max, kwargs...)

Everything `build_mpm_model` needs besides the bodies.

| keyword | default | |
|---|---|---|
| `dx` | | node spacing |
| `t_max` | | end time |
| `domain` | `OpenDomain()` | `OpenDomain()` or `BoxDomain(lo, hi)` (walls of `NoSlipBoundary`) |
| `grid_type` | `SparseGrid` | `SparseGrid` or `DenseGrid` (needs a `BoxDomain`) |
| `ppc_1d` | 2 | particles per cell and axis (particle spacing `dx / ppc_1d`) |
| `cfl_number` | 0.4 | |
| `dt_max` | 0.01 | |
| `boundary_conditions` | `NullBoundaryCondition()` | `NoSlipBoundary()` (walls), `Clamp(shape; velocity)`; several: a tuple `(bc1, bc2)` |
| `external_force` | `NoExternalForce()` | `ConstantGravity(g)`, `AccelerationField(a)`, `FFTSelfGravity(G)`; several: a tuple `(f1, f2)` |
| `shapefunction` | `QuadraticSpline()` | |
| `transfer` | `APIC()` | `APIC()` / `PolyPIC()`, each optionally with `heating = true` |
| `contact` | `NoContact()` | `NoContact()`: all bodies share one grid; otherwise every body gets its own velocity field |
| `seed` | 0 | seed of randomly initialized material states (e.g. flaws) |
| `sort_interval` | 0 | sort the particles in Morton order every n steps (0: never); allocates the reorder buffers |
| `particle_buffer` | `false` | `true`: reorder buffers without automatic sorting (for your own `sort_particles!` calls) |
| `backend` | `CPU()` | |
"""
@kwdef struct SimulationSetup{G, BC, EF, SF, B, T, DM, TR, CT}
    # Grid
    dx::T
    domain::DM = OpenDomain()
    grid_type::Type{G} = SparseGrid

    # Time stepping
    t_max::T
    cfl_number::T = typeof(dx)(0.4)
    dt_max::T = typeof(dx)(0.01)

    # Discretization and physics
    ppc_1d::Int = 2
    boundary_conditions::BC = NullBoundaryCondition()
    external_force::EF = NoExternalForce()
    shapefunction::SF = QuadraticSpline()
    transfer::TR = APIC()
    contact::CT = NoContact()
    seed::Int = 0
    sort_interval::Int = 0
    particle_buffer::Bool = false

    # Backend
    backend::B = CPU()
end


function bounding_box(positions::AbstractArray{SVector{3, T}}) where {T}
    isempty(positions) && throw(ArgumentError("bounding_box: no positions"))
    return reduce((a, b) -> min.(a, b), positions), reduce((a, b) -> max.(a, b), positions)
end


# ---------------------------------------------------------------------------- #
#                               Grid construction                              #
# ---------------------------------------------------------------------------- #
function _build_grid(::Type{<:DenseGrid}, setup::SimulationSetup, origin, N, positions)
    return DenseGrid(setup.dx, origin, N, setup.domain; backend = setup.backend)
end

function _build_grid(::Type{<:SparseGrid}, setup::SimulationSetup, origin, N, positions)
    n_tiles   = count_tiles(positions, setup.dx, origin, setup.shapefunction, index_box(N))
    max_tiles = max(64, cld(5 * n_tiles, 4))        # 25 % headroom, the pool grows if needed
    return SparseGrid(setup.dx, origin, N, setup.domain; backend = setup.backend, max_tiles)
end

# positions of the parts that belong to field / body f
_positions_of(part_data, set_body, f) = reduce(vcat, [d.pos for (d, b) in zip(part_data, set_body) if b == f])

# Without contact all bodies share one grid (type stable, the default). A contact
# algorithm gets a MultiFieldGrid: one grid of `grid_type` per body, all with the
# same nodes (node (i, j, k) is the same point in every field); a SparseGrid
# field is sized for the particles of its own body.
function _build_model_grid(contact::AbstractContact, setup::SimulationSetup, origin, N, part_data, set_body,
                           n_bodies::Val)
    if !needs_fields(contact)
        return _build_grid(setup.grid_type, setup, origin, N, reduce(vcat, map(d -> d.pos, part_data)))
    end
    fields = ntuple(f -> _build_grid(setup.grid_type, setup, origin, N, _positions_of(part_data, set_body, f)), n_bodies)
    return MultiFieldGrid(fields, set_body; mass_gradient = needs_mass_gradient(contact))
end

# FractureContact: K = 1 + split + dust fields per body (body-major). The base
# field is sized for the body, the crack side and dust fields start empty (a
# SparseGrid field grows its pool on demand). set_field: base field of every set.
function _build_model_grid(contact::FractureContact, setup::SimulationSetup, origin, N, part_data, set_body,
                           ::Val{n_bodies}) where {n_bodies}
    n_stencil = length(get_support_offsets(setup.shapefunction)[1])^3
    (contact.split | contact.dust) && n_stencil > 32 &&
        throw(ArgumentError("FractureContact: the field mask holds 32 stencil nodes (2 bits each in a UInt64), " *
                            "$(nameof(typeof(setup.shapefunction))) has $n_stencil"))
    K = fields_per_group(contact)
    no_positions = similar(first(part_data).pos, 0)
    fields = ntuple(n_bodies * K) do f
        b, slot = (f - 1) ÷ K + 1, (f - 1) % K
        positions = slot == 0 ? _positions_of(part_data, set_body, b) : no_positions
        _build_grid(setup.grid_type, setup, origin, N, positions)
    end
    set_field = map(b -> (b - 1) * K + 1, set_body)
    return MultiFieldGrid(fields, set_field; mass_gradient = needs_mass_gradient(contact))
end


# ---------------------------------------------------------------------------- #
#                                    Checks                                    #
# ---------------------------------------------------------------------------- #
# The setup takes a single boundary condition / force or a tuple, the model only tuples
_as_tuple(x::Tuple) = x
_as_tuple(x) = (x,)

function _check_setup(setup::SimulationSetup)
    setup.domain isa OpenDomain && any(needs_walls, _as_tuple(setup.boundary_conditions)) &&
        throw(ArgumentError("a boundary condition (e.g. NoSlipBoundary) needs walls: use domain = BoxDomain(lo, hi)"))
    setup.domain isa OpenDomain && setup.grid_type <: DenseGrid &&
        throw(ArgumentError("a DenseGrid needs a BoxDomain: use domain = BoxDomain(lo, hi) or grid_type = SparseGrid"))
    setup.sort_interval >= 0 ||
        throw(ArgumentError("sort_interval must be >= 0, got $(setup.sort_interval)"))
    return nothing
end

# With heating the transfer losses go into the internal energy. Materials without
# one cannot take them up: the heat of their particles is lost (as without heating).
function _check_transfer_setup(transfer::AbstractTransfer, spline, part_data)
    check_transfer(transfer, spline)
    transfer_heating(transfer) || return nothing
    foreach(part_data) do d
        has_internal_energy(d.material) ||
            @warn "$(nameof(typeof(transfer)))(heating=true): $(nameof(typeof(d.material))) has no internal energy, the transfer heat of its particles is lost."
    end
    return nothing
end


# ---------------------------------------------------------------------------- #
#                                 Model builder                                #
# ---------------------------------------------------------------------------- #
"""
    build_mpm_model(bodies, setup) -> MPMModel

Fills the bodies with particles (one particle set per part), builds the grid of
the domain, scatters the initial state to the grid and does the initial half
kick. With a contact algorithm every body is one contact group.
"""
function build_mpm_model(bodies::Tuple{Vararg{Body}}, setup::SimulationSetup{G, BC, EF, SF, B, T}) where {G, BC, EF, SF, B, T}
    _check_setup(setup)
    spacing = setup.dx / setup.ppc_1d

    # particles of every part, one particle set per part (CPU)
    body_data = map(body -> body_particles(body, spacing, T), bodies)
    part_data = _flatten(body_data)
    set_body  = _flatten(map((d, b) -> map(Returns(b), d), body_data, tuple_indices(body_data)))
    _check_transfer_setup(setup.transfer, setup.shapefunction, part_data)

    # grid nodes of the domain and of the initial particles
    pmin, pmax = bounding_box(reduce(vcat, map(d -> d.pos, part_data)))
    origin, N  = grid_nodes(domain_to(T, setup.domain), setup.dx, pmin, pmax, setup.shapefunction)
    grid_fields = _build_model_grid(setup.contact, setup, origin, N, part_data, set_body, Val(length(bodies)))

    # particle sets (+ device copies of the data needed for the initial P2G)
    particle_counter = UInt32(1)
    rng = Random.Xoshiro(setup.seed)
    built = map(part_data) do data
        mat_state_type = typeof(initial_material_state(data.material))
        n_p = length(data.pos)

        # States of all particles of the part at once (e.g. Grady-Kipp flaws are distributed
        # over the whole part). The returned material carries the sampled data of THIS part.
        material, states = initial_material_states(data.material, rng, n_p, sum(data.vol))

        particle_vector = Vector{Particle{T, mat_state_type}}(undef, n_p)
        @inbounds for i in 1:n_p
            particle_vector[i] = Particle(
                id         = particle_counter,
                pos        = data.pos[i],
                mass       = data.mass[i],
                V0         = data.vol[i],
                mat_state  = states[i],
                wave_speed = T(soundspeed(material, states[i]) + norm(data.vel[i])),  # initial CFL
            )
            particle_counter += UInt32(1)
        end

        # arrays inside the material (flaws) go to the backend as well: adapt(backend, x)
        # walks the nested structs (Adapt.@adapt_structure) and converts every array
        particle_set = SoAParticleSet(particle_vector, adapt(setup.backend, material), setup.backend;
                                      buffer = setup.particle_buffer || setup.sort_interval > 0)

        return (
            set    = particle_set,
            pos    = _to_backend(setup.backend, data.pos),
            vel    = _to_backend(setup.backend, data.vel),
            mass   = _to_backend(setup.backend, data.mass),
            affine = data.affine,
        )
    end
    particle_sets = map(b -> b.set, built)
    # FractureContact: per-particle fields (a new name: `grid` is captured below, no reassignment)
    grid = attach_fracture(setup.contact, grid_fields, particle_sets)

    # Initial P2G (SparseGrid: activates its tiles first; MultiFieldGrid: every part
    # into the field of its body)
    prepare_initial_p2g!(grid, particle_sets, setup.shapefunction)
    foreach(built, tuple_indices(built)) do b, s
        initial_p2g!(grid, s, b.pos, b.vel, b.affine, b.mass, setup.shapefunction)
    end
    external_force = map(f -> init_external_force(f, grid), _as_tuple(setup.external_force))
    apply_external_forces!(external_force, grid, zero(T))

    model = MPMModel(
        particle_sets       = particle_sets,
        grid                = grid,
        boundary_conditions = _as_tuple(setup.boundary_conditions),
        external_force      = external_force,
        shapefunction       = setup.shapefunction,
        transfer            = setup.transfer,
        contact             = setup.contact,
        backend             = setup.backend,
        t                   = zero(T),
        dt_previous         = zero(T),      # the Float64 default 0.0 of MPMModel fails for T = Float32
        t_max               = setup.t_max,
        dt_max              = setup.dt_max,
        cfl_number          = setup.cfl_number,
        sort_interval       = setup.sort_interval,
    )

    # -- initial dt/2 kick --
    initial_dt = min(courant_timestep(model), model.t_max)
    prepare_contact!(model.contact, model.grid, model.particle_sets, model.shapefunction)
    apply_contact!(model.contact, model.grid, model.transfer, BeforeKick())
    grid_kick!(model.grid, T(0.5) * initial_dt) # half time step
    apply_contact!(model.contact, model.grid, model.transfer, AfterKick(T(0.5) * initial_dt))
    apply_boundary_condition!(model.boundary_conditions, model.grid, model.t)
    model.sort_interval > 0 && sort_particles!(model)
    grid_reset!(model.grid, model.particle_sets, model.shapefunction)
    model.dt_previous = initial_dt

    return model
end