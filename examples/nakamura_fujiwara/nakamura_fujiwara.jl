# Nakamura & Fujiwara (1991): 0.2 g nylon sphere, 3.2 km/s, into a basalt sphere (D = 6 cm).
# Setup as in Schäfer et al. (2016), Sec. 4.4. t = 0 is the first contact.
#
#   julia -t auto --project=examples nakamura_fujiwara.jl --dx 1e-3 --damage BA95
#   julia -t auto --project=examples nakamura_fujiwara.jl --transfer APIC --heating

using SmashMPM
using ArgParse
using KernelAbstractions: CPU

function read_args()
    s = ArgParseSettings(description = "Nakamura & Fujiwara impact experiment")
    @add_arg_table! s begin
        "--backend";          arg_type = String;  default = "cuda";    range_tester = in(("cuda", "cpu"));     help = "cuda or cpu"
        "--output_dir";       arg_type = String;  default = "output/nakamura_fujiwara"

        "--dx";               arg_type = Float64; default = 1.2e-3;    help = "grid spacing (m)"
        "--ppc_1d";           arg_type = Int;     default = 2;         help = "particles per cell and axis"
        "--cfl";              arg_type = Float64; default = 0.4
        "--t_after";          arg_type = Float64; default = 50e-6;     help = "simulated time after impact (s)"
        "--dt_export";        arg_type = Float64; default = 1e-6;      help = "export interval (s)"
        "--seed";             arg_type = Int;     default = 0;         help = "seed of the flaw distribution"
        "--transfer";         arg_type = String;  default = "PolyPIC"; range_tester = in(("APIC", "PolyPIC")); help = "APIC or PolyPIC"
        "--heating";          action = :store_true;                    help = "book transfer and contact losses as heat"

        "--velocity";         arg_type = Float64; default = 3200.0;    help = "impact velocity (m/s)"
        "--impact_angle";     arg_type = Float64; default = 30.0;      help = "deg, 0 = head-on"

        "--damage";           arg_type = String;  default = "BA94";    range_tester = in(("BA94", "BA95"));    help = "BA94 or BA95"
        "--weibull_k";        arg_type = Float64; default = 0.0;       help = "basalt (1/m^3), 0: 3e35 (BA94) or 6e34 (BA95, fitted for tau_c = 1.45e-6, dx = 1.2e-3)"
        "--weibull_m";        arg_type = Float64; default = 8.5;       help = "basalt"
        "--lag";              arg_type = Float64; default = 2.0;       help = "BA94: delay of the stress response, tau = lag dx / c"
        "--tau_c";            arg_type = Float64; default = 1.45e-6;   help = "BA95: delayed damage, 1 / (maximum damage rate) in s, 0 = no delay"
        "--delay_a";          arg_type = Float64; default = 10.0;      help = "BA95: delayed damage, sharpness of the rate limit"

        "--fracture_contact"; arg_type = Bool;    default = true;      help = "false: no contact, bodies stick together"
        "--split";            arg_type = Bool;    default = true;      help = "separate field for the second crack flank"
        "--dust";             arg_type = Bool;    default = true;      help = "separate field for fully damaged particles"
        "--D_split";          arg_type = Float64; default = 0.3;       help = "nodal damage above which a crack is split"
        "--mu_body";          arg_type = Float64; default = Inf
        "--mu_crack";         arg_type = Float64; default = 0.6
        "--mu_dust";          arg_type = Float64; default = 0.6
    end
    args = parse_args(ARGS, s; as_symbols = true)
    iszero(args[:weibull_k]) && (args[:weibull_k] = args[:damage] == "BA95" ? 6e34 : 3e35)
    return (; args...)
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
grady_kipp(E, k, m) = args.damage == "BA94" ?
    GradyKipp94Damage{Float64}(; E, k, m, lag = args.lag, stretch = 5.1, rs_factor = 1.0) :
    GradyKipp95Damage{Float64}(; E, k, m, tau_c = args.tau_c, a = args.delay_a)

basalt = Basalt(damage     = grady_kipp(53.1e9, args.weibull_k, args.weibull_m),
                plasticity = J2Plasticity(σ_y0 = 3.5e9),
                viscosity  = BulkViscosity())

# Without damage the projectile fragments stretch without limit (det F -> Inf).
# k and m give a tensile strength of about 75 MPa at 1 cm^3.
nylon = Nylon(damage = grady_kipp(219e6, 1.6e10, 9.0), viscosity = BulkViscosity())


# ---------------------------------------------------------------------------- #
#                                   Geometry                                   #
# ---------------------------------------------------------------------------- #
# Flight along +x, offset b in y, so z = 0 is the symmetry plane.
# 30 deg corresponds to b = 25 % of the target diameter.
R_T = 0.03
R_P = cbrt(3 * 0.2e-3 / (4π * nylon.ρ))
b   = R_T * sind(args.impact_angle)

gap       = 4 * args.dx
t_impact  = gap / args.velocity
x_contact = -sqrt((R_T + R_P)^2 - b^2)

target     = Body(Part(Sphere(radius = R_T), basalt))
projectile = Body(Part(Sphere(radius = R_P, center = (x_contact - gap, b, 0)), nylon);
                  velocity = (args.velocity, 0, 0))


# ---------------------------------------------------------------------------- #
#                                  Simulation                                  #
# ---------------------------------------------------------------------------- #
transfer = args.transfer == "APIC" ? APIC(heating = args.heating) : PolyPIC(heating = args.heating)

contact = args.fracture_contact ?
    FractureContact(μ_body = args.mu_body, μ_crack = args.mu_crack, μ_dust = args.mu_dust,
                    split = args.split, dust = args.dust, D_split = args.D_split,
                    normals = ParticleMassGradient()) :
    NoContact()

setup = SimulationSetup(
    dx         = args.dx,
    ppc_1d     = args.ppc_1d,
    cfl_number = args.cfl,
    t_max      = round(args.t_after / args.dt_export) * args.dt_export,  # exactly on the last export
    dt_max     = args.dt_export,
    transfer   = transfer,
    contact    = contact,
    seed       = args.seed,
    backend    = BACKEND,
)

model = build_mpm_model((target, projectile), setup)
model.t = -t_impact

n_target, n_projectile = length.(getproperty.(model.particle_sets, :particles))
println("Backend: $(args.backend), $(args.transfer), heating: $(args.heating), damage: $(args.damage)")
println("Particles: $n_target (target), $n_projectile (projectile)")
println("R_P = $(round(1e3 * R_P, digits = 2)) mm, b = $(round(1e3 * b, digits = 2)) mm, impact after $(round(1e6 * t_impact, digits = 2)) µs")

# read by analyze_fragments.jl
mkpath(args.output_dir)
open(joinpath(args.output_dir, "run_params.txt"), "w") do io
    for key in sort!(collect(keys(args)))
        println(io, key, " = ", args[key])
    end
end

solve!(model, HDF5Exporter(interval = args.dt_export, output_dir = args.output_dir, filename_prefix = "nf_"))
println("Done, output in $(args.output_dir)")