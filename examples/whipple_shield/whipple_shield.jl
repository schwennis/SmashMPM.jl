using SmashMPM
using StaticArrays
using KernelAbstractions: CPU


# ---------------------------------------------------------------------------- #
#                                    Backend                                   #
# ---------------------------------------------------------------------------- #
const USE_CUDA = true      # false: CPU (start julia with -t auto)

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

const T = Float64 # Backend independent precision, has to be Float64 to conserve energy and angular momentum


# ---------------------------------------------------------------------------- #
#                               Impact Parameters                              #
# ---------------------------------------------------------------------------- #
const VISCOSITY = BulkViscosity()
const PLASTICITY = J2Plasticity(σ_y0=2.75e8, H=6e8)
const PROJECTILE_MATERIAL = Aluminum(T; viscosity=VISCOSITY, plasticity=PLASTICITY)
const BUMPER_MATERIAL = Aluminum(T; viscosity=VISCOSITY, plasticity=PLASTICITY)
const REAR_WALL_MATERIAL = Aluminum(T; viscosity=VISCOSITY, plasticity=PLASTICITY)

const IMPACT_VELOCITY = T(8e3) # m/s
const IMPACT_ANGLE = T(0) # rad
const PROJECTILE_RADIUS = T(2.5e-3) # m
const INITIAL_SEPARATION = T(10e-3) # m, distance between projectile and bumper

const PLATE_SIZE = T(50e-3) # m

const NR_BUMPERS = 1
const BUMPER_DISTANCE = T(10e-3) # m
const BUMPER_THICKNESS = T(1e-3)  # m

const REAR_WALL_SEPARATION = T(20e-3) # m
const REAR_WALL_THICKNESS = T(2e-3) # m, set to zero to remove rear wall

const CLAMPED_CELLS = 2 # Width of the clamped edge of the plates in cells (at least 2)

# ---------------------------------------------------------------------------- #
#                             Simulation Parameters                            #
# ---------------------------------------------------------------------------- #
const DX = T(0.25e-3) # m, Bumper thickness should be at least a few DX
const PPC_1D = 2
const CFL_NUMBER = T(0.4)
const DT_MAX = T(1e-7)
const T_MAX = 1.5 * (INITIAL_SEPARATION + NR_BUMPERS * BUMPER_DISTANCE + REAR_WALL_SEPARATION + REAR_WALL_THICKNESS) / IMPACT_VELOCITY # s, time to impact + time to travel through bumpers and rear wall

const N_EXPORTS = 60
const EXPORT_GRID = false


# ---------------------------------------------------------------------------- #
#                                    Checks                                    #
# ---------------------------------------------------------------------------- #
@assert BUMPER_THICKNESS >= 2 * DX "BUMPER_THICKNESS must be at least 2 * DX to avoid numerical issues."
@assert BUMPER_DISTANCE >= 2 * DX "BUMPER_DISTANCE must be at least 2 * DX to avoid numerical issues."
@assert REAR_WALL_THICKNESS == 0 || REAR_WALL_THICKNESS >= 2 * DX "REAR_WALL_THICKNESS must be at least 2 * DX to avoid numerical issues."
@assert REAR_WALL_SEPARATION >= 2 * DX "REAR_WALL_SEPARATION must be at least 2 * DX to avoid numerical issues."
@assert INITIAL_SEPARATION >= 2 * DX "INITIAL_SEPARATION must be at least 2 * DX to avoid numerical issues."



# ---------------------------------------------------------------------------- #
#                                    Bodies                                    #
# ---------------------------------------------------------------------------- #
println("Creating bodies...")

# Projectile
impact_dir = SVector{3, T}(cos(IMPACT_ANGLE), sin(IMPACT_ANGLE), 0)
projectile_center = -impact_dir * (INITIAL_SEPARATION + PROJECTILE_RADIUS)

projectile_shape = Sphere(radius = PROJECTILE_RADIUS, center = projectile_center)
projectile_body = Body(Part(projectile_shape, PROJECTILE_MATERIAL); velocity = impact_dir * IMPACT_VELOCITY)
bodies = (projectile_body,)

# Bumpers and rear wall: plates in the y-z plane, clamped along their edges
plate(center_x, thickness, material) =
    Body(Part(RectangularPrism(width = thickness, height = PLATE_SIZE, depth = PLATE_SIZE, center = (center_x, 0, 0)),
              material))

# Clamp of the edges of a plate: a block around the plate without its inner part.
# It sticks out of the plate by 2 DX (more than the 1.5 DX reach of the spline), and
# the inner opening ends between two node planes (+ DX / 2).
const CLAMP_MARGIN = 2 * DX
const CLAMP_OPENING = PLATE_SIZE - 2 * CLAMPED_CELLS * DX + DX
function plate_clamp(center_x, thickness)
    width = thickness + 2 * CLAMP_MARGIN
    outer = PLATE_SIZE + 2 * CLAMP_MARGIN
    block   = RectangularPrism(width = width, height = outer, depth = outer, center = (center_x, 0, 0))
    opening = RectangularPrism(width = 2 * width, height = CLAMP_OPENING, depth = CLAMP_OPENING, center = (center_x, 0, 0))
    return Clamp(setdiff(block, opening))
end
clamps = ()

for i in 0:NR_BUMPERS-1
    global bodies, clamps
    center_x = i * BUMPER_DISTANCE + BUMPER_THICKNESS / 2
    bodies = (bodies..., plate(center_x, BUMPER_THICKNESS, BUMPER_MATERIAL))
    clamps = (clamps..., plate_clamp(center_x, BUMPER_THICKNESS))
end

if REAR_WALL_THICKNESS > 0
    rear_wall_center_x = NR_BUMPERS * BUMPER_DISTANCE + REAR_WALL_SEPARATION + REAR_WALL_THICKNESS / 2
    bodies = (bodies..., plate(rear_wall_center_x, REAR_WALL_THICKNESS, REAR_WALL_MATERIAL))
    clamps = (clamps..., plate_clamp(rear_wall_center_x, REAR_WALL_THICKNESS))
end


# ---------------------------------------------------------------------------- #
#                                   Exporter                                   #
# ---------------------------------------------------------------------------- #
exporter = HDF5Exporter(
    interval=T(T_MAX / N_EXPORTS),
    output_dir=joinpath(@__DIR__, "output"),
    filename_prefix="whipple_shield",
    write_xdmf=true,
    compression_level=5,
    export_grid=EXPORT_GRID
)


println("Setting up simulation...")
sim_setup = SimulationSetup(
    dx                      = DX,
    domain                  = OpenDomain(),     # debris leaves freely, only the plate edges are held
    grid_type               = SparseGrid,
    cfl_number              = CFL_NUMBER,
    t_max                   = T_MAX,
    dt_max                  = DT_MAX,
    ppc_1d                  = PPC_1D,
    boundary_conditions     = clamps,
    backend                 = BACKEND,
)

model = build_mpm_model(bodies, sim_setup)

N_total = sum(length(ps.particles) for ps in model.particle_sets)
if N_total > 1e6
    @warn "Total number of particles is $N_total, which may lead to long simulation times."
elseif N_total < 1e5
    @warn "Total number of particles is $N_total, which may lead to poor resolution."
else
    println("Total number of particles is $N_total, which is within the recommended range.")
end

println("Simulation set up with $(length(bodies)) bodies.")
println("Total number of particles: $N_total")
println("Simulation time: $T_MAX s, Time step limit: $DT_MAX s, CFL number: $CFL_NUMBER")



# ---------------------------------------------------------------------------- #
#                                      Run                                     #
# ---------------------------------------------------------------------------- #
solve!(model, exporter)


println("Simulation complete. Exported data to $(exporter.output_dir).")
