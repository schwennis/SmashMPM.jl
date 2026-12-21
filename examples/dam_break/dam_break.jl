using SmashMPM
using StaticArrays
using KernelAbstractions: CPU


# ---------------------------------------------------------------------------- #
#                                    Backend                                   #
# ---------------------------------------------------------------------------- #
const USE_CUDA = false     # true: CUDA GPU (needs CUDA.jl)

if USE_CUDA
    println("Using CUDA backend...")
    using CUDA
    CUDA.set_runtime_version!(local_toolkit=true)   # true if local CUDA toolkit is installed, false if using system CUDA
    CUDA.allowscalar(false)
    const BACKEND = CUDABackend()
else
    println("Using CPU backend using $(Threads.nthreads()) threads...")
    const BACKEND = CPU()
end

const T = Float64 # Backend independent precision


# ---------------------------------------------------------------------------- #
#                               Tank Parameters                                #
# ---------------------------------------------------------------------------- #
# Axes: x = length, y = width, z = height (gravity points in -z)
const GRAVITY = T(9.81)                 # m/s^2

const TANK_SIZE_X = T(10.0)             # length of the tank in m
const TANK_SIZE_Y = T(5.0)              # width of the tank in m
const TANK_SIZE_Z = T(5.0)              # height of the tank in m

const WATER_SIZE_X = T(3.0)             # m, initial length of the water column
const WATER_SIZE_Y = TANK_SIZE_Y        # m, initial width of the water column (wall to wall)
const WATER_SIZE_Z = T(0.7) * TANK_SIZE_Z   # m, initial height of the water column

# Column with a square cross-section (x, y) over the full height of the tank, clamped at the floor and at the top
const COLUMN_WIDTH = T(1.0)             # m, edge length of the cross-section
const CLAMPED_CELLS = 2                 # Number of cells the column reaches into the walls (floor and top).

const INITIAL_SEPARATION = T(2.0)       # m, distance between water column and column


# ---------------------------------------------------------------------------- #
#                            Simulation Parameters                             #
# ---------------------------------------------------------------------------- #
const DX = T(0.08)                       # m, DX = 0.02 would be ≈ 25 million water particles
const PPC_1D = 2
const CFL_NUMBER = T(0.4)
const DT_MAX = T(1e-3)
const T_MAX = T(4.0)                   # s, the front hits the column after ≈ 0.5 s

const N_EXPORTS = T_MAX * T(30)
const EXPORT_GRID = false


# ---------------------------------------------------------------------------- #
#                                  Materials                                   #
# ---------------------------------------------------------------------------- #
# Artificial sound speed: ≈ 10 times the free fall velocity of the water column
const WATER_SOUNDSPEED = 10 * sqrt(2 * GRAVITY * WATER_SIZE_Z)  # m/s
const WATER_DENSITY = T(1000.0)         # kg/m^3

# Weakly compressible water without shear strength
const WATER_EOS = MurnaghanEOS(WATER_DENSITY, WATER_DENSITY * WATER_SOUNDSPEED^2, T(7), T(1))
const WATER_ELASTICITY = HypoElasticity(zero(T))
const WATER_MATERIAL = SolidMaterial(; eos=WATER_EOS, elasticity=WATER_ELASTICITY,
                                     plasticity=NullPlasticity(), damage=NoDamage(),
                                     viscosity=BulkViscosity(), ρ=WATER_DENSITY)

# Stiff column, the water pressure is of the order of 1e4 Pa (E = 2e7 Pa: deflection of a few cm)
const COLUMN_MATERIAL = NeoHookean(E=T(2e7), ν=T(0.3), ρ=T(2500.0))


# ---------------------------------------------------------------------------- #
#                                    Checks                                    #
# ---------------------------------------------------------------------------- #
const COLUMN_X_MAX = WATER_SIZE_X + INITIAL_SEPARATION + COLUMN_WIDTH

@assert COLUMN_X_MAX < TANK_SIZE_X "Water column, separation and column must fit into TANK_SIZE_X."
@assert WATER_SIZE_Z <= TANK_SIZE_Z "WATER_SIZE_Z must not exceed TANK_SIZE_Z."
@assert COLUMN_WIDTH <= TANK_SIZE_Y "The column must fit into the tank."
@assert COLUMN_WIDTH >= 2 * DX "COLUMN_WIDTH must be at least 2 * DX to avoid numerical issues."
@assert INITIAL_SEPARATION >= 2 * DX "INITIAL_SEPARATION must be at least 2 * DX to avoid numerical issues."
@assert CLAMPED_CELLS > 0 "CLAMPED_CELLS must be positive."


# ---------------------------------------------------------------------------- #
#                                    Bodies                                    #
# ---------------------------------------------------------------------------- #
println("Creating bodies...")

# Water column in the corner x = y = z = 0 of the tank, spanning the full width
water_shape = RectangularPrism(width = WATER_SIZE_X, height = WATER_SIZE_Y, depth = WATER_SIZE_Z,
                               center = (WATER_SIZE_X / 2, WATER_SIZE_Y / 2, WATER_SIZE_Z / 2))
water_body = Body(Part(water_shape, WATER_MATERIAL))

# Column, centered in y. It reaches CLAMPED_CELLS cells into the floor and into the top wall
# (nodes outside the tank have zero momentum), which clamps both ends.
column_shape = RectangularPrism(width = COLUMN_WIDTH, height = COLUMN_WIDTH, depth = TANK_SIZE_Z + 2 * CLAMPED_CELLS * DX,
                                center = (WATER_SIZE_X + INITIAL_SEPARATION + COLUMN_WIDTH / 2, TANK_SIZE_Y / 2, TANK_SIZE_Z / 2))
column_body = Body(Part(column_shape, COLUMN_MATERIAL))

bodies = (water_body, column_body)


# ---------------------------------------------------------------------------- #
#                                    Domain                                    #
# ---------------------------------------------------------------------------- #
# The tank: walls (NoSlipBoundary) at the faces of the box. The water touches the walls at
# x = 0, y = 0 and y = TANK_SIZE_Y; the column reaches into floor and top.
const TANK = BoxDomain((0, 0, 0), (TANK_SIZE_X, TANK_SIZE_Y, TANK_SIZE_Z))


# ---------------------------------------------------------------------------- #
#                                   Exporter                                   #
# ---------------------------------------------------------------------------- #
exporter = HDF5Exporter(
    interval=T(T_MAX / N_EXPORTS),
    output_dir=joinpath(@__DIR__, "output"),
    filename_prefix="dam_break",
    write_xdmf=true,
    compression_level=5,
    export_grid=EXPORT_GRID
)


println("Setting up simulation...")
sim_setup = SimulationSetup(
    dx                      = DX,
    domain                  = TANK,
    grid_type               = SparseGrid,
    cfl_number              = CFL_NUMBER,
    t_max                   = T_MAX,
    dt_max                  = DT_MAX,
    ppc_1d                  = PPC_1D,
    boundary_condition      = NoSlipBoundary(),
    external_force          = ConstantGravity((0, 0, -GRAVITY)),
    backend                 = BACKEND,
)

model = build_mpm_model(bodies, sim_setup)

N_water = length(model.particle_sets[1].particles)
N_total = sum(length(ps.particles) for ps in model.particle_sets)

println("Simulation set up with $(length(bodies)) bodies.")
println("Water particles: $N_water, total number of particles: $N_total")
println("Simulation time: $T_MAX s, Time step limit: $DT_MAX s, CFL number: $CFL_NUMBER, water sound speed: $(round(WATER_SOUNDSPEED, digits=1)) m/s")


# ---------------------------------------------------------------------------- #
#                                     Run                                      #
# ---------------------------------------------------------------------------- #
solve!(model, exporter)


println("Simulation complete. Exported data to $(exporter.output_dir).")
