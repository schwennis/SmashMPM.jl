# ---------------------------------------------------------------------------- #
#                      Domain options for the SparseGrid                       #
# ---------------------------------------------------------------------------- #
# SimulationSetup(domain = ...) accepts
#   AutoDomain()   (default) open domain for NullBoundaryCondition, otherwise a
#                  box fitted around the bodies (like the DenseGrid)
#   OpenDomain()   always unbounded (open boundary conditions)
#   FittedBox()    always a box fitted around the bodies incl. padding + buffer_width
#                  (+ buffer_width_hi on the upper side, default: same as buffer_width)
# The DenseGrid ignores this option (it is always a fitted box).
struct AutoDomain end
struct FittedBox end

resolve_domain(::AutoDomain, ::NullBoundaryCondition, N) = OpenDomain()
resolve_domain(::AutoDomain, ::AbstractBoundaryCondition, N) = BoxDomain(N)
resolve_domain(::FittedBox, ::AbstractBoundaryCondition, N) = BoxDomain(N)
resolve_domain(::OpenDomain, ::NullBoundaryCondition, N) = OpenDomain()
resolve_domain(::OpenDomain, bc::AbstractBoundaryCondition, N) =
    error("$(typeof(bc)) needs walls and cannot be combined with an OpenDomain. " *
          "Use NullBoundaryCondition for open boundaries or domain = FittedBox().")


@kwdef struct SimulationSetup{G, P, BC, EF, SF, B, T, E, DM, TR, CT, CG}
    # Grid
    dx::T
    grid_type::Type{G} = DenseGrid
    padding::Int = 2
    buffer_width::SVector{3, Int} = zero(SVector{3, Int})
    buffer_width_hi::SVector{3, Int} = buffer_width     # extra nodes on the upper side (default: symmetric)
    domain::DM = AutoDomain()           # only used by the SparseGrid

    # Properties
    cfl_number::T = typeof(dx)(0.4)
    t_max::T
    dt_max::T = typeof(dx)(0.01)
    ppc_1d::Int = 2
    particle_set_type::Type{P} = SoAParticleSet
    boundary_condition::BC = NullBoundaryCondition()
    external_force::EF = NoExternalForce()
    shapefunction::SF = QuadraticSpline()
    transfer::TR = APIC()               # APIC() / PolyPIC(), each optionally with heating = true
    contact::CT = NoContact()           # NoContact() (bodies share one grid) / BardenhagenContact(μ = ...)
    contact_groups::CG = nothing        # nothing: one field per body; (1, 1, 2): bodies 1, 2 share field 1
    seed::Int = 0                       # seed for randomly initialized material states (e.g. flaws)

    # Export Settings
    exporter::E = NoExporter()
    export_time_interval::T = typeof(dx)(0.1)

    # Backend
    backend::B = CPU()
end


function bounding_box(positions::AbstractArray{SVector{3, T}}) where {T}
    @assert !isempty(positions) "Positions array is empty. Cannot compute bounding box."
    min_corner = positions[1]
    max_corner = positions[1]

    for pos in positions
        min_corner = min.(min_corner, pos)
        max_corner = max.(max_corner, pos)
    end

    return min_corner, max_corner
end

# ---------------------------------------------------------------------------- #
#                               Grid construction                              #
# ---------------------------------------------------------------------------- #
function _build_grid(::Type{<:DenseGrid}, setup::SimulationSetup, N, origin, positions)
    return DenseGrid(setup.dx, N, origin, setup.padding, setup.backend)
end

function _build_grid(::Type{<:SparseGrid}, setup::SimulationSetup, N, origin, positions)
    domain    = resolve_domain(setup.domain, setup.boundary_condition, N)
    n_tiles   = count_tiles(positions, setup.dx, origin, setup.shapefunction; domain)
    max_tiles = max(64, cld(5 * n_tiles, 4))        # 25 % headroom, the pool grows if needed
    return SparseGrid(setup.dx, origin; domain, padding=setup.padding,
                      backend=setup.backend, max_tiles)
end


# ---------------------------------------------------------------------------- #
#                          Contact: one field per body                         #
# ---------------------------------------------------------------------------- #
"""
    contact_fields(contact_groups, n_bodies) -> NTuple{n_bodies, Int}

Field of every body. `nothing`: one field per body. Otherwise the group numbers
1..n of the bodies (no gaps); bodies of the same group share a field and stick
together as without contact, e.g. the parts of a multi-material projectile.
"""
contact_fields(::Nothing, n_bodies::Int) = ntuple(identity, n_bodies)
function contact_fields(groups, n_bodies::Int)
    length(groups) == n_bodies ||
        throw(ArgumentError("contact_groups needs one group per body ($n_bodies), got $(length(groups))"))
    fields = ntuple(b -> Int(groups[b]), n_bodies)
    sort(unique(collect(fields))) == 1:maximum(fields) ||
        throw(ArgumentError("contact_groups must use the numbers 1..n without gaps, got $groups"))
    return fields
end

# Without contact all bodies share one grid (type stable, the default). A contact
# algorithm gets a MultiFieldGrid: one grid of `grid_type` per field, all with the
# same box N and origin (node (i, j, k) is the same point in every field); a
# SparseGrid field is sized for the particles of its own bodies.
function _build_model_grid(contact::AbstractContact, setup::SimulationSetup, N, origin, bodies_data, all_positions)
    if !needs_fields(contact)
        isnothing(setup.contact_groups) ||
            throw(ArgumentError("contact_groups needs a contact algorithm, e.g. contact = BardenhagenContact()"))
        return _build_grid(setup.grid_type, setup, N, origin, all_positions)
    end
    set_field = contact_fields(setup.contact_groups, length(bodies_data))
    fields = map(1:maximum(set_field)) do f
        positions = reduce(vcat, [d.pos for (d, s) in zip(bodies_data, set_field) if s == f])
        _build_grid(setup.grid_type, setup, N, origin, positions)
    end
    return MultiFieldGrid(Tuple(fields), set_field; mass_gradient = needs_mass_gradient(contact))
end

# FractureContact: K = 1 + split + dust fields per group (group-major). The base
# field is sized for the group, the crack side and dust fields start empty (a
# SparseGrid field grows its pool on demand). set_field: base field of every body.
function _build_model_grid(contact::FractureContact, setup::SimulationSetup, N, origin, bodies_data, all_positions)
    n_stencil = length(get_support_offsets(setup.shapefunction)[1])^3
    (contact.split | contact.dust) && n_stencil > 32 &&
        throw(ArgumentError("FractureContact: the field mask holds 32 stencil nodes (2 bits each in a UInt64), " *
                            "$(nameof(typeof(setup.shapefunction))) has $n_stencil"))
    groups = contact_fields(setup.contact_groups, length(bodies_data))
    K      = fields_per_group(contact)
    no_positions = similar(all_positions, 0)
    fields = map(1:maximum(groups) * K) do f
        g, slot = (f - 1) ÷ K + 1, (f - 1) % K
        positions = slot == 0 ? reduce(vcat, [d.pos for (d, s) in zip(bodies_data, groups) if s == g]) : no_positions
        _build_grid(setup.grid_type, setup, N, origin, positions)
    end
    set_field = map(g -> (g - 1) * K + 1, groups)
    return MultiFieldGrid(Tuple(fields), set_field; mass_gradient = needs_mass_gradient(contact))
end


# With heating the transfer losses go into the internal energy. Materials without
# one cannot take them up: the heat of their particles is lost (as without heating).
function _check_transfer_setup(transfer::AbstractTransfer, spline, bodies)
    check_transfer(transfer, spline)
    transfer_heating(transfer) || return nothing
    for body in bodies
        has_internal_energy(body.material) ||
            @warn "$(typeof(transfer).name.name)(heating=true): $(nameof(typeof(body.material))) has no internal energy, the transfer heat of its particles is lost."
    end
    return nothing
end

# ---------------------------------------------------------------------------- #
#                                 Model builder                                #
# ---------------------------------------------------------------------------- #
function build_mpm_model(bodies::Tuple, setup::SimulationSetup{G, P, BC, EF, SF, B, T}) where {G, T, P<:AbstractParticleSet, BC<:AbstractBoundaryCondition, EF<:AbstractExternalForce, SF<:AbstractShapeFunction, B}
    particle_spacing = setup.dx / setup.ppc_1d

    all_positions = SVector{3, T}[]

    bodies_data = map(bodies) do body
        pos, vel, mass, vol = generate_particles(body.shape, particle_spacing, body.material.ρ, body.velocity, body.rot_vector)
        return (pos=pos, vel=vel, mass=mass, vol=vol, affine=initial_affine_matrix(body), material=body.material)
    end

    # Positionen für die Bounding Box sammeln
    for data in bodies_data
        append!(all_positions, data.pos)
    end

    # Grid geometry (for an OpenDomain only the origin matters)
    min_corner, max_corner = bounding_box(all_positions)
    grid_length = max_corner - min_corner .+ particle_spacing

    margin_lo = setup.padding .+ setup.buffer_width
    margin_hi = setup.padding .+ setup.buffer_width_hi

    N = SVector{3, Int}(ceil.(Int, grid_length ./ setup.dx)) .+ margin_lo .+ margin_hi
    origin = min_corner .- margin_lo * setup.dx .- T(0.5) * particle_spacing

    grid_fields = _build_model_grid(setup.contact, setup, N, origin, bodies_data, all_positions)
    
    # Create Particle Sets (+ device copies of the data needed for the initial P2G)
    particle_counter = UInt32(1)
    rng = Random.Xoshiro(setup.seed)
    built = map(bodies_data) do data
        mat_state_type = typeof(initial_material_state(data.material))
        n_p = length(data.pos)
        V_body = sum(data.vol)

        # States of all particles of the body at once (e.g. Grady-Kipp flaws are distributed
        # over the whole body). The returned material carries the sampled data of THIS body.
        material, states = initial_material_states(data.material, rng, n_p, V_body)

        # Lokale Arrays pro Body auf CPU
        particle_vector = Vector{Particle{T, mat_state_type}}(undef, n_p)

        @inbounds for i in 1:n_p
            state_i = states[i]
            particle_vector[i] = Particle(
                id=particle_counter,
                pos=data.pos[i],
                mass=data.mass[i],
                V0=data.vol[i],
                mat_state=state_i,
                wave_speed=T(soundspeed(material, state_i) + norm(data.vel[i])),  # initial CFL
            )
            particle_counter += UInt32(1)
        end

        # arrays inside the material (flaws) go to the backend as well. adapt(backend, x)
        # (KernelAbstractions) walks the nested structs (Adapt.@adapt_structure) and
        # converts every array to the array type of the backend.
        material_dev = adapt(setup.backend, material)
        particle_set = setup.particle_set_type(particle_vector, material_dev, setup.backend)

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
    _check_transfer_setup(setup.transfer, setup.shapefunction, bodies)

    # Initial P2G (SparseGrid: activates its tiles first and swaps them to the read state;
    # MultiFieldGrid: every body into its own field)
    prepare_initial_p2g!(grid, particle_sets, setup.shapefunction)
    foreach(built, tuple_indices(built)) do b, s
        initial_p2g!(grid, s, b.pos, b.vel, b.affine, b.mass, setup.shapefunction)
    end
    external_force = init_external_force(setup.external_force, grid)
    apply_external_forces!(external_force, grid, zero(T))
    
    model =  MPMModel(
        particle_sets = particle_sets, 
        grid = grid, 
        boundary_condition = setup.boundary_condition, 
        external_force = external_force, 
        shapefunction = setup.shapefunction, 
        transfer = setup.transfer,
        contact = setup.contact,
        backend = setup.backend,
        t = zero(T), 
        dt_previous = zero(T),      # the Float64 default 0.0 of MPMModel fails for T = Float32
        t_max = setup.t_max, 
        dt_max =setup.dt_max,
        cfl_number = setup.cfl_number
    )

    # -- initial dt/2 kick --
    initial_dt = min(courant_timestep(model), model.t_max)
    apply_contact!(model.contact, model.grid, model.transfer, BeforeKick())
    grid_kick!(model.grid, T(0.5) * initial_dt) # half time step
    apply_contact!(model.contact, model.grid, model.transfer, AfterKick(T(0.5) * initial_dt))
    apply_boundary_condition!(model.boundary_condition, model.grid)
    grid_reset!(model.grid, model.particle_sets, model.shapefunction)
    model.dt_previous = initial_dt

    return model
end