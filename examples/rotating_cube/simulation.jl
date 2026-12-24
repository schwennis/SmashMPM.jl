using SmashMPM
using StaticArrays
using KernelAbstractions: CPU


# ---------------------------------------------------------------------------- #
#                                    Backend                                   #
# ---------------------------------------------------------------------------- #
const USE_CUDA = false      # false: CPU (start julia with -t auto)

if USE_CUDA
    println("Using CUDA backend...")
    using CUDA
    CUDA.set_runtime_version!(local_toolkit=true)   # true if local CUDA toolkit is installed, false if using system CUDA
    println("CUDA device: ", CUDA.name(CUDA.device()))
    CUDA.allowscalar(false)
    const BACKEND = CUDABackend()
else
    println("Using CPU backend using $(Threads.nthreads()) threads...")
    const BACKEND = CPU()
end

const T = Float64


# ---------------------------------------------------------------------------- #
#                             Simulation Parameters                            #
# ---------------------------------------------------------------------------- #
const DX = T(0.05)
const T_MAX = T(10.0)
const PPC_1D = 2
const CFL_NUMBER = T(0.4)
const DT_MAX = T(1e-3)

const SAVE_TIME_INTERVAL = T(0.1)   # Save simulation state every .1 seconds

# ---------------------------------------------------------------------------- #
#                                Cube Parameters                               #
# ---------------------------------------------------------------------------- #
const CUBE_SIZE = T(1.0)
const CUBE_MATERIAL = NeoHookean(E=T(1e6), ν=T(0.3), ρ=T(1000.0))
# const CUBE_MATERIAL = NeoHookean(E=T(1e6), ν=T(0.3), ρ=T(1000.0))
const CUBE_ROT_SPEED = T(2)  # radians per second

# Dense grid box around the cube with room for the corners of the rotating cube
# (half diagonal √2/2 ≈ 0.71 in the x-y plane); no walls (NullBoundaryCondition)
const BOX_HALF = T(0.9)


function main()
    println("Creating cube body...")
    cube = Body(Part(RectangularPrism(width = CUBE_SIZE, height = CUBE_SIZE, depth = CUBE_SIZE), CUBE_MATERIAL);
                angular_velocity = (0, 0, CUBE_ROT_SPEED))

    exporter = HDF5Exporter(
        interval=SAVE_TIME_INTERVAL,
        output_dir="output",
        filename_prefix="rotating_cube",
        write_xdmf=true,
        export_grid=true
    )

    println("Setting up simulation...")
    sim_setup = SimulationSetup(
        dx=DX,
        domain=BoxDomain((-BOX_HALF, -BOX_HALF, -BOX_HALF), (BOX_HALF, BOX_HALF, BOX_HALF)),
        grid_type=DenseGrid,
        t_max=T_MAX,
        ppc_1d=PPC_1D,
        cfl_number=CFL_NUMBER,
        dt_max=DT_MAX,
        backend=BACKEND
    )

    println("Setting up Model...")
    model = build_mpm_model((cube,), sim_setup)

    N_particles = length(model.particle_sets[1].particles)
    grid_dimensions = size(model.grid.state_read)
    println("Simulation setup complete. Number of particles: $N_particles, Grid dimensions: $grid_dimensions")

    stats = benchmark_solve!(model, exporter)
    println("\nSimulation complete.")

    display(stats)
end

main()
