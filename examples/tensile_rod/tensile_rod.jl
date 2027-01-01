# Tensile test of a basalt rod (D = 1 cm, L = 3 cm) at constant strain rate.
# 3D counterpart of test_cases/tensile_rod of miluphcuda (2D, dimensionless units),
# with the material of examples/nakamura_fujiwara: same m, delayed damage and contact defaults.
#
#   |<-grip->|<-flaw free->|<------- flawed gauge ------->|<-flaw free->|<-grip->|     x ->
#  -15      -13           -11                             11            13       15 mm
#
#   julia -t auto --project=examples examples/tensile_rod/tensile_rod.jl --strain_rate 300
#   julia -t auto --project=examples examples/tensile_rod/tensile_rod.jl --strain_rate 100 178 316 562 1000 --seed 0 1 2 3 4
#
# Every combination of --strain_rate and --seed is one run with its own directory.
# The directory name holds damage, start, k, m, tau_c, dx, rate and seed. For variants of anything
# else (transfer, contact, geometry, delay_a, min_cells) use another --output_dir, or the older run is overwritten.
 
using SmashMPM
using ArgParse
using Printf
using StaticArrays
using KernelAbstractions: CPU
 
function read_args()
    s = ArgParseSettings(description = "Tensile test of a basalt rod")
    @add_arg_table! s begin
        "--backend";          arg_type = String;  default = "cpu";    range_tester = in(("cuda", "cpu"));     help = "cuda or cpu"
        "--output_dir";       arg_type = String;  default = "output/tensile_rod"; help = "every run gets a subdirectory"
 
        "--strain_rate";      arg_type = Float64; default = [300.0];   nargs = '+'; range_tester = >(0);       help = "nominal strain rate(s) (1/s)"
        "--seed";             arg_type = Int;     default = [0];       nargs = '+';                            help = "seed(s) of the flaw distribution"
        "--start";            arg_type = String;  default = "linear";  range_tester = in(("linear", "rest"));  help = "linear: uniform strain rate from t = 0, rest: only the grips move (miluphcuda)"
 
        "--length";           arg_type = Float64; default = 0.03;      help = "rod length incl. grips (m)"
        "--diameter";         arg_type = Float64; default = 0.01;      help = "rod diameter (m)"
        "--grip";             arg_type = Float64; default = 2e-3;      help = "clamped length at each end (m)"
        "--flaw_free";        arg_type = Float64; default = 2e-3;      help = "length without flaws next to each grip (m)"
        "--grip_lateral";     arg_type = String;  default = "free";    range_tester = in(("free", "fixed"));   help = "lateral motion in the grips, fixed: as miluphcuda"
 
        "--dx";               arg_type = Float64; default = 0.5e-3;    help = "grid spacing (m)"
        "--ppc_1d";           arg_type = Int;     default = 2;         help = "particles per cell and axis"
        "--cfl";              arg_type = Float64; default = 0.4
        "--t_end";            arg_type = Float64; default = 0.0;       help = "simulated time (s), 0: from the Grady-Kipp failure time"
        "--n_export";         arg_type = Int;     default = 20;        range_tester = >=(1); help = "number of HDF5 outputs"
        "--record_every";     arg_type = Int;     default = 1;         range_tester = >=(1); help = "steps between two rows of series.csv"
        "--transfer";         arg_type = String;  default = "PolyPIC"; range_tester = in(("APIC", "PolyPIC")); help = "APIC or PolyPIC"
        "--heating";          action = :store_true;                    help = "book transfer and contact losses as heat"
 
        "--damage";           arg_type = String;  default = "BA95";    range_tester = in(("BA94", "BA95"));    help = "BA94 or BA95"
        "--weibull_k";        arg_type = Float64; default = 3e35;      help = "basalt (1/m^3)"
        "--weibull_m";        arg_type = Float64; default = 8.5;       help = "basalt"
        "--tau_c";            arg_type = Float64; default = 1.45e-6;   help = "delayed damage, 1 / (maximum damage rate) in s, 0 = no delay"
        "--delay_a";          arg_type = Float64; default = 10.0;      help = "delayed damage, sharpness of the rate limit"
        "--min_cells";        arg_type = Float64; default = -1.0;      help = "lower bound of the delay, tau >= min_cells dx / c0, < 0: 1 / cg_factor (0 if tau_c = 0)"
 
        "--fracture_contact"; arg_type = Bool;    default = true;      help = "false: no contact between crack flanks"
        "--split";            arg_type = Bool;    default = true;      help = "separate field for the second crack flank"
        "--dust";             arg_type = Bool;    default = true;      help = "separate field for fully damaged particles"
        "--D_split";          arg_type = Float64; default = 0.3;       help = "nodal damage above which a crack is split"
        "--mu_crack";         arg_type = Float64; default = 0.6
        "--mu_dust";          arg_type = Float64; default = 0.6
    end
    return (; parse_args(ARGS, s; as_symbols = true)...)
end
 
const args = read_args()
 
if args.backend == "cuda"
    using CUDA
    # CUDA.set_runtime_version!(local_toolkit = true)
    CUDA.allowscalar(false)
    const BACKEND = CUDABackend()
else
    const BACKEND = CPU()
end
 
 
# ---------------------------------------------------------------------------- #
#                                   Materials                                  #
# ---------------------------------------------------------------------------- #
const E_DAMAGE  = 53.1e9        # converts stress to strain in the damage model
const CG_FACTOR = 0.4           # crack speed / longitudinal wave speed
 
const MIN_CELLS = args.min_cells >= 0 ? args.min_cells : (args.tau_c > 0 ? 1 / CG_FACTOR : 0.0)
const DELAY     = (; args.tau_c, a = args.delay_a, min_cells = MIN_CELLS)     # delayed damage
 
grady_kipp(E, k, m) = args.damage == "BA94" ?
    GradyKipp94Damage{Float64}(; E, k, m, cg_factor = CG_FACTOR, stretch = 5.1, rs_factor = 1.0, DELAY...) :
    GradyKipp95Damage{Float64}(; E, k, m, cg_factor = CG_FACTOR, DELAY...)
 
make_basalt(damage) = Basalt(; damage, plasticity = J2Plasticity(σ_y0 = 3.5e9), viscosity = BulkViscosity())
 
const BASALT        = make_basalt(grady_kipp(E_DAMAGE, args.weibull_k, args.weibull_m))
const BASALT_INTACT = make_basalt(NoDamage())     # same elasticity, cannot break
 
# elastic constants of the undamaged material
const K0  = BASALT.eos.A
const MU  = BASALT.elasticity.μ
const RHO = BASALT.eos.ρ0
const NU  = (3K0 - 2MU) / (2 * (3K0 + MU))
const C_L = sqrt((K0 + 4MU / 3) / RHO)            # longitudinal wave
const C_B = sqrt(9K0 * MU / (3K0 + MU) / RHO)     # bar wave
 
 
# ---------------------------------------------------------------------------- #
#                                   Geometry                                   #
# ---------------------------------------------------------------------------- #
# The free length ends at the first clamped node planes x = ±X_HELD. The grip faces
# lie half a cell further inside, so rounding cannot change the set of clamped nodes.
const DX     = args.dx
const R      = args.diameter / 2
const I_HELD = round(Int, (args.length / 2 - args.grip) / DX)
const X_HELD = I_HELD * DX
const X_FLAW = X_HELD - args.flaw_free            # flaws only for |x| < X_FLAW
 
args.length / 2 - X_HELD >= 1.99DX || error("the grips must be at least 2 dx long: increase --grip or reduce --dx")
X_FLAW > 0 || error("no flawed material left: reduce --grip or --flaw_free")
 
# Both parts use the particle lattice of the whole rod, so they fit together exactly.
# One body: the parts are welded, but the flaws are distributed only over the first one.
function rod_parts()
    rod = Cylinder(radius = R, height = args.length, euler_angles = (0, π / 2, 0))     # axis along x
    args.flaw_free > 0 || return (Part(rod, BASALT),)
    gauge = RectangularPrism(width = 2X_FLAW, height = 4R, depth = 4R)
    return (Part(rod ∩ gauge, BASALT), Part(setdiff(rod, gauge), BASALT_INTACT))
end
 
# linear: v_x = rate x between the grips and the Poisson contraction of uniaxial stress,
#         so the whole gauge is loaded at once without a wave from the grips
# rest:   the load arrives as an elastic wave with the stress ρ c v_grip
function start_velocity(rate)
    linear = args.start == "linear"
    return function (x)
        abs(x[1]) >= X_HELD && return SVector(sign(x[1]) * rate * X_HELD, 0.0, 0.0)
        return linear ? rate * SVector(x[1], -NU * x[2], -NU * x[3]) : zero(SVector{3, Float64})
    end
end
 
function grip(side, rate)
    inner, outer = X_HELD - DX / 2, args.length / 2 + 4DX
    box = RectangularPrism(width = outer - inner, height = 2R + 8DX, depth = 2R + 8DX,
                           center = (side * (inner + outer) / 2, 0, 0))
    fixed = args.grip_lateral == "fixed"
    return Clamp(box; velocity = (side * rate * X_HELD, 0, 0), components = (true, fixed, fixed))
end
 
 
# ---------------------------------------------------------------------------- #
#                                Simulated time                                #
# ---------------------------------------------------------------------------- #
# Failure time: Grady & Kipp (1980) peak stress at constant strain rate, but not before
# the weakest flaw of the gauge is active. Afterwards time for the cracks to cross the rod.
function failure_time(rate)
    k, m = args.weibull_k, args.weibull_m
    c_g  = CG_FACTOR * C_L
    α    = 8π * c_g^3 * k / ((m + 1) * (m + 2) * (m + 3))
    t_gk = ((m + 4) * α * rate^m)^(-1 / (m + 3))
    ε_min = (k * π * R^2 * 2X_FLAW)^(-1 / m)
    t_wave = args.start == "rest" ? X_HELD / C_B : 0.0
    t_delay = max(args.tau_c, MIN_CELLS * DX / C_L)
    return max(t_gk, ε_min / rate) + t_delay + t_wave
end
 
end_time(rate) = args.t_end > 0 ? args.t_end : 2 * failure_time(rate) + 6R / (CG_FACTOR * C_L)
 
 
# ---------------------------------------------------------------------------- #
#                                  Time series                                 #
# ---------------------------------------------------------------------------- #
# Axial stress averaged over the gauge and over three slabs (left, middle, right end of
# the gauge). Equal slab stresses mean dynamic equilibrium, as in a split Hopkinson bar.
# Particles are selected by their initial position; their order never changes.
function gauge_sections(model)
    w = max(0.2X_FLAW, 2DX)
    slabs = ((-X_FLAW, X_FLAW), (-X_FLAW, -X_FLAW + w), (-w / 2, w / 2), (X_FLAW - w, X_FLAW))
    x0 = Array(model.particle_sets[1].particles.pos.x)          # set 1: flawed part
    return map(((lo, hi),) -> findall(x -> lo <= x <= hi, x0), slabs)
end
 
const SERIES_HEADER = "t,eps_nominal,eps_F,s_gauge,s_left,s_mid,s_right,D_mean,D_full,E_kin,E_int,E_el"
 
function record!(io, model, sections, rate)
    cpu = SmashMPM.model_to_cpu(model)
    set = cpu.particle_sets[1]
    p   = set.particles
    n   = length(p.mass)
    σ   = SmashMPM._particle_stress(set, DX)        # without artificial viscosity
    s   = map(idx -> sum(i -> σ[i][1, 1], idx) / length(idx), sections)     # equal particle volumes
    ε_F = sum(i -> p.F[i][1, 1] - 1, 1:n) / n       # only meaningful before failure
    D   = [SmashMPM.damage_variable(st.damage_state) for st in p.mat_state]
    E   = energy_budget(cpu)
    row = (model.t, rate * model.t, ε_F, s..., sum(D) / n, count(>=(0.99), D) / n, E.kinetic, E.internal, E.elastic)
    println(io, join((@sprintf("%.8e", v) for v in row), ","))
end
 
 
# ---------------------------------------------------------------------------- #
#                                  Simulation                                  #
# ---------------------------------------------------------------------------- #
function write_params(dir, rate, seed, t_end, V_flaw)
    params = Dict{Symbol, Any}(pairs(args)...)
    merge!(params, Dict(:strain_rate => rate, :seed => seed, :t_end => t_end, :x_held => X_HELD, :x_flaw => X_FLAW,
                        :V_flaw => V_flaw, :rho => RHO, :c_l => C_L, :c_g => CG_FACTOR * C_L, :E_damage => E_DAMAGE))
    open(joinpath(dir, "run_params.txt"), "w") do io
        for key in sort!(collect(keys(params)))
            println(io, key, " = ", params[key])
        end
    end
end
 
function run_rod(rate, seed)
    dir = mkpath(joinpath(args.output_dir,
                          @sprintf("%s_%s_k%g_m%g_tauc%gus_dx%gmm_rate%g_seed%d", args.damage, args.start,
                                   args.weibull_k, args.weibull_m, 1e6 * args.tau_c, 1e3 * DX, rate, seed)))
    foreach(rm, filter(f -> startswith(basename(f), "rod_"), readdir(dir, join = true)))    # outputs of an older run
 
    transfer = args.transfer == "APIC" ? APIC(heating = args.heating) : PolyPIC(heating = args.heating)
    contact = args.fracture_contact ?
        FractureContact(μ_crack = args.mu_crack, μ_dust = args.mu_dust, split = args.split, dust = args.dust,
                        D_split = args.D_split, normals = ParticleMassGradient()) :
        NoContact()
 
    t_end     = end_time(rate)
    dt_export = t_end / args.n_export
    setup = SimulationSetup(
        dx                  = DX,
        ppc_1d              = args.ppc_1d,
        cfl_number          = args.cfl,
        t_max               = args.n_export * dt_export,    # exactly on the last export
        dt_max              = dt_export,
        boundary_conditions = (grip(-1, rate), grip(1, rate)),
        transfer            = transfer,
        contact             = contact,
        seed                = seed,
        backend             = BACKEND,
    )
    model = build_mpm_model((Body(rod_parts()...; velocity = start_velocity(rate)),), setup)
    sections = gauge_sections(model)
    write_params(dir, rate, seed, t_end, sum(model.particle_sets[1].particles.V0))
 
    @printf("\n%s\nrate %g 1/s, v_grip %.3f m/s, seed %d, %d particles, t_end %.2f µs, expected failure %.2f µs\n",
            dir, rate, rate * X_HELD, seed, sum(s -> length(s.particles), model.particle_sets),
            1e6 * t_end, 1e6 * failure_time(rate))
 
    exporter = HDF5Exporter(interval = dt_export, output_dir = dir, filename_prefix = "rod_",
                            particle_fields = (:velocity, :mass, :stress, :id, "mat_state/damage"))
 
    # Same loop as solve!, plus the time series between the HDF5 outputs
    open(joinpath(dir, "series.csv"), "w") do io
        println(io, SERIES_HEADER)
        record!(io, model, sections, rate)
        write_output(exporter, model, 0)
        step = 0
        while model.t < model.t_max
            step!(model, dt_export)
            step += 1
            done = model.t >= model.t_max
            (done || step % args.record_every == 0) && record!(io, model, sections, rate)
            if done || model.t == round(model.t / dt_export) * dt_export
                write_output(exporter, model, step)
                flush(io)
                @printf("  t = %6.2f µs, step %d\n", 1e6 * model.t, step)
                flush(stdout)
            end
        end
    end
end
 
println("Backend: $(args.backend), $(args.transfer), heating: $(args.heating), damage: $(args.damage), start: $(args.start)")
for rate in args.strain_rate, seed in args.seed
    run_rod(rate, seed)
end
println("Done, output in $(args.output_dir)")
 