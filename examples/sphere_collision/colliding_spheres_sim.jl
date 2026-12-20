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
const IMPACT_VELOCITY = T(1)      # m/s
const IMPACT_PARAMETER = T(0.5)   # Impact parameter (0 = head-on, 1 = grazing)
const SPHERE_RADIUS = T(0.5)
const INITIAL_SEPARATION = 2 * SPHERE_RADIUS + T(1.0)
const TIME_TO_COLLISION = (INITIAL_SEPARATION - 2 * SPHERE_RADIUS) / IMPACT_VELOCITY


# ---------------------------------------------------------------------------- #
#                             Simulation Parameters                            #
# ---------------------------------------------------------------------------- #
const DX = T(0.03)
const T_MAX = 3 * TIME_TO_COLLISION  # Run simulation for thrice the time to collision
const PPC_1D = 2
const CFL_NUMBER = T(0.4)
const DT_MAX = T(1e-3)


# ---------------------------------------------------------------------------- #
#                                Export Settings                               #
# ---------------------------------------------------------------------------- #
const ANIMATION_TIME = 5 # real seconds
const FPS = 30
const SAVE_TIME_INTERVAL = T_MAX / (ANIMATION_TIME * FPS)   # 150 frames


# ---------------------------------------------------------------------------- #
#                               Sphere Materials                               #
# ---------------------------------------------------------------------------- #
const SPHERE1_MATERIAL = Basalt(T; eos = TillotsonEOS, elasticity = HypoElasticity)
const SPHERE2_MATERIAL = Basalt(T; eos = TillotsonEOS, elasticity = HypoElasticity)


# ---------------------------------------------------------------------------- #
#                                Create Spheres                                #
# ---------------------------------------------------------------------------- #
println("Setting up simulation...")

sphere1 = Body(Part(Sphere(radius = SPHERE_RADIUS, center = (-INITIAL_SEPARATION / 2, 0, 0)), SPHERE1_MATERIAL);
               velocity = (IMPACT_VELOCITY / 2, 0, 0))
sphere2 = Body(Part(Sphere(radius = SPHERE_RADIUS, center = (INITIAL_SEPARATION / 2, IMPACT_PARAMETER * 2 * SPHERE_RADIUS, 0)),
                    SPHERE2_MATERIAL);
               velocity = (-IMPACT_VELOCITY / 2, 0, 0))

bodies = (sphere1, sphere2)


exporter = HDF5Exporter(
    interval = SAVE_TIME_INTERVAL,
    output_dir = "output",
    filename_prefix = "colliding_spheres_",
    write_xdmf = true,
    compression_level = 3,
    export_particles = true,
    export_grid = false
)

# open domain (default) on a sparse grid (default), no walls
sim_setup = SimulationSetup(
    dx = DX,
    cfl_number = CFL_NUMBER,
    t_max = T_MAX,
    dt_max = DT_MAX,
    ppc_1d = PPC_1D,
    backend = BACKEND,
)

model = build_mpm_model(bodies, sim_setup)

N_particles = sum(length(ps.particles) for ps in model.particle_sets)
println("Simulation setup complete. Number of particles: $N_particles")


solve!(model, exporter)
