module SmashMPM

using StructArrays
using StaticArrays
using LinearAlgebra
using Random

using KernelAbstractions
import AcceleratedKernels as AK
using Adapt
using Atomix
using Atomix: @atomic
using AbstractFFTs: rfft, irfft
import FFTW                          # CPU backend of AbstractFFTs

using JLD2
using HDF5
using Printf

include("helpers.jl")

include("materials.jl")
export AbstractMaterial, AbstractMaterialState, NoMaterialState     # Abstract types
export material_model, soundspeed, initial_material_state, initial_material_states   # Material model interface
export NeoHookean, LinearElastic                                    # hyperelastic materials
export NoMaterialModel                                              # Debugging / Fallback
export SolidMaterial, SolidMaterialState, remake_state              # Solid materials
export ConstitutiveContext, Kinematics                              # shared input of the components
export AbstractEquationOfState, AbstractPorosity, AbstractElasticity # component slots
export AbstractPlasticity, AbstractDamage, AbstractArtificialViscosity
export init_state, init_states
export update_eos
export PolytropicEOS, PolytropicState
export MurnaghanEOS, MurnaghanState                                 # Murnaghan EOS
export TillotsonEOS, TillotsonState                                 # Tillotson EOS
export HypoElasticity, HyperElasticity     # Hypoelastic strength model
export HypoElasticState, HyperElasticState    # Hyperelastic strength model
export BulkViscosity, NoViscosity
export NoPorosity            # porosity
export NullPlasticity, YieldPlasticity, PlasticState                # plasticity framework
export AbstractStrength, VonMisesStrength, CollinsStrength, LundborgYanStrength
export RadialReturn, DilatantFlow, NoSoftening, PlasticHeatSoftening, EnergySoftening
export J2Plasticity, J2PlasticState, CollinsPlasticity, LundborgPlasticity   # presets
export NoDamage, GradyKipp94Damage, GradyKipp94State, GradyKipp95Damage, GradyKipp95State
export YanGradyKippDamage, YanGradyKippState
export ShearDamage, ShearDamageState, CombinedDamage, CombinedDamageState
# Material configs
export Basalt, Iron, Aluminum, Nylon

include("shapefunctions.jl")
export QuadraticSpline
export shapefunction

include("transfer.jl")
export AbstractTransfer, APIC, PolyPIC


include("particles.jl")
export AbstractParticleSet, Particle, SoAParticleSet

include("grid.jl")
export AbstractGrid, DenseGrid, GridNode
export SparseGrid, TileHashMap
export AbstractDomain, OpenDomain, BoxDomain
export MultiFieldGrid
export activate_tiles!, to_dense
export grid_reset!

include("boundary_conditions.jl")
export AbstractBoundaryCondition, NullBoundaryCondition, NoSlipBoundary
export apply_boundary_condition!

include("external_forces.jl")
export AbstractExternalForce, NoExternalForce, ConstantGravity, AccelerationField
export FFTSelfGravity
export apply_external_forces!

include("contact.jl")
export AbstractContact, NoContact, BardenhagenContact, FractureContact
export AbstractNormals, SplineMassGradient, ParticleMassGradient
export fracture_field_usage
export prepare_contact!, apply_contact!, ContactStage, BeforeKick, AfterKick

include("setup/geometry.jl")
include("setup/mesh.jl")
include("setup/bodies.jl")
export AbstractShape, Sphere, Cylinder, RectangularPrism, TriangleMesh
export generate_particles
export Part, Body

include("boundary_conditions/clamp.jl")     # needs the shapes
export Clamp

include("mpm_model.jl")
export MPMModel

include("particles/morton_sort.jl")          # needs the grids and the model
export sort_particles!

include("setup/initial_p2g.jl")

include("export/extract_velocities.jl")
include("export/exporter.jl")
include("export/hdf5_exporter.jl")
include("export/async_exporter.jl")
include("export/extract_particle_fields.jl")
export AbstractExporter, NoExporter, HDF5Exporter, JLD2Exporter, AsyncExporter
export write_output, finish_output

include("setup/build_sim.jl")
export SimulationSetup, build_mpm_model

include("solver.jl")
export g2p2g!, courant_timestep, energy_budget

include("solver/step_timer.jl")
include("solver/solve.jl")
include("solver/benchmark_solve.jl")
export step!, solve!
export benchmark_solve!, SolveStatistics, write_statistics
end