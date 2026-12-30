@kwdef mutable struct MPMModel{
    T, 
    MGT<:Tuple, 
    GT<:AbstractGrid,
    BC<:Tuple{Vararg{AbstractBoundaryCondition}},
    EF<:Tuple{Vararg{AbstractExternalForce}},
    SF<:AbstractShapeFunction,
    TR<:AbstractTransfer,
    CT<:AbstractContact,
    B
}

    particle_sets::MGT
    grid::GT
    boundary_conditions::BC = ()       # always tuples, () = none
    external_force::EF = ()
    shapefunction::SF = QuadraticSpline()
    transfer::TR = APIC()
    contact::CT = NoContact()           # NoContact: bodies share one grid; otherwise grid is a MultiFieldGrid

    backend::B = CPU()

    t::T = 0.0
    t_max::T
    dt_max::T = 0.001
    dt_previous::T = 0.0
    cfl_number::T = 0.4

    sort_interval::Int = 0              # Morton sort of the particles every n steps, 0: never
    steps_since_sort::Int = 0
end



function model_to_cpu(model::MPMModel)
    if model.backend isa CPU
        return model
    end

    cpu_particle_sets = map(model.particle_sets) do p_set
        SoAParticleSet(
            adapt(Array, p_set.particles),
            adapt(Array, p_set.particles_buffer),
            adapt(Array, p_set.material)
        )
    end

    cpu_grid = grid_to_cpu(model.grid)

    cpu_model = MPMModel(
        particle_sets = cpu_particle_sets,
        grid = cpu_grid,
        boundary_conditions = model.boundary_conditions,
        external_force = model.external_force,
        shapefunction = model.shapefunction,
        transfer = model.transfer,
        contact = model.contact,
        backend = CPU(),
        t = model.t,
        t_max = model.t_max,
        dt_previous = model.dt_previous,
        dt_max = model.dt_max,
        cfl_number = model.cfl_number,
        sort_interval = model.sort_interval,
        steps_since_sort = model.steps_since_sort
    )
    return cpu_model
end

"""
    model_snapshot(model) -> MPMModel on the CPU

Copy of the model that does not change when the simulation goes on. `model_to_cpu`
already copies the arrays of a GPU model, but returns a CPU model itself.
"""
model_snapshot(model::MPMModel) = model.backend isa CPU ? deepcopy(model) : model_to_cpu(model)


# ---------------------------------------------------------------------------- #
#                              Grid -> CPU copies                              #
# ---------------------------------------------------------------------------- #
function grid_to_cpu(grid::DenseGrid)
    return DenseGrid(
        adapt(Array, grid.state_read),
        adapt(Array, grid.state_write),
        grid.domain,
        grid.origin,
        grid.inv_dx
    )
end

# Stays sparse (a dense copy of an open domain can be arbitrarily large).
# Use to_dense(grid) explicitly where a DenseGrid is required.
function grid_to_cpu(grid::SparseGrid)
    return SparseGrid(
        adapt(Array, grid.state_read),
        adapt(Array, grid.state_write),
        adapt(Array, grid.map_read),
        adapt(Array, grid.map_write),
        grid.n_active_read,
        grid.n_active_write,
        grid.domain,
        grid.nodes,
        grid.origin,
        grid.inv_dx
    )
end

# Every field to the CPU (each stays sparse / dense as it is)
function grid_to_cpu(grid::MultiFieldGrid)
    fields = map(grid_to_cpu, grid.fields)
    return MultiFieldGrid(
        fields,
        isnothing(grid.mass_gradient) ? nothing : map(g -> adapt(Array, g), grid.mass_gradient),
        grid.set_field,
        fracture_to_cpu(grid.fracture),
        ContactNodes(fields, !isnothing(grid.mass_gradient)),       # work lists: rebuilt every step
        grid.origin,
        grid.inv_dx
    )
end