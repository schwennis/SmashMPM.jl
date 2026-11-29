# SmashMPM.jl
 
**S**elf-gravitating **M**eshfree **A**nalysis of **S**hock & **H**ypervelocity


![SMASH Logo](assets/logo/smash_logo.svg)

A Julia implementation of the Material Point Method (MPM) for impact and hypervelocity simulations of solid bodies. The solver runs on the CPU (multithreaded) and on GPUs through [KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl) with a single code base.
 
> **Status:** Pre-Release. The API may change.

---
 
## Installation
 
Julia 1.13 or newer is required.
1. Clone the repo:
```bash
git clone https://github.com/schwennis/SmashMPM.jl
cd SmashMPM.jl
```
2. Install the dependecies:
```bash
julia --project -e 'using Pkg; Pkg.instantiate()'
```
3. Optional: Install CUDA.jl for GPU runs:
```bash
julia --project -e 'using Pkg; Pkg.add("CUDA")'
```
 
## Running the Examples
 
The examples live in [`examples/`](examples). Each example consists of a simulation script and a script that checks conservation of energy and angular momentum.
 
| Example | Simulation | Conservation check |
|---|---|---|
| Rotating cube | `examples/rotating_cube/simulation.jl` | `examples/rotating_cube/conservation_check.jl` |
| Colliding spheres | `examples/sphere_collision/colliding_spheres_sim.jl` | `examples/sphere_collision/conservation_check.jl` |
 
### 1. Set up an environment for the examples
 
The examples need a few packages that are not dependencies of SmashMPM itself (`CairoMakie` and `Glob` for the checks, `CUDA` for GPU runs). Install them in a separate environment so the package's `Project.toml` stays untouched:
 
```bash
julia --project=examples -e 'using Pkg; Pkg.develop(path="."); Pkg.add(["CairoMakie", "Glob", "CUDA"])'
```
 
`CUDA` can be left out if you only run on the CPU.
 
### 2. Choose the backend
 
Both simulation scripts select the backend with a variable at the top of the file. The default is the GPU:
 
```julia
backend_to_use = :cuda    # change to :cpu to run without a GPU
```
 
For CPU runs, start Julia with multiple threads, e.g. `julia -t auto`.
 
### 3. Run the simulation
 
Run all commands from the repository root, since the output is written to `./output`:
 
```bash
julia -t auto --project=examples examples/sphere_collision/colliding_spheres_sim.jl
```
 
The simulation writes one HDF5 file and one XDMF file (`.xmf`) per output step to `output/`, e.g. `colliding_spheres000042.h5` / `.xmf`. Progress and an ETA are printed to the console.
 
Simulation parameters (resolution `DX`, end time `T_MAX`, output interval, materials, impact parameters, ...) are constants at the top of each script.
 
### 4. Visualize
 
Open the `.xmf` files in [ParaView](https://www.paraview.org/) with the XDMF reader. Particles and the grid are loaded together as one time series.
 
### 5. Check conservation
 
After the simulation has finished:
 
```bash
julia --project=examples examples/sphere_collision/conservation_check.jl
```
 
The script reads all matching HDF5 files from `output/`, prints the final relative deviation of kinetic energy and angular momentum (for particles and for the grid), and saves the plot `energy_and_particle_angular_momentum.png` in the current directory.
 
Note that the two examples write to the same output directory under different file prefixes (`rotating_cube*` and `colliding_spheres*`). The conservation checks pick their own files by prefix. The time window evaluated in the sphere collision check is hard-coded in the script and may need adjusting if you change the simulation parameters.
 
## Transfer schemes

The particle-grid transfer is chosen in the `SimulationSetup`:

```julia
setup = SimulationSetup(dx = 0.1, t_max = 1.0, transfer = PolyPIC(heating = true))
```

| Transfer | Modes | Notes |
|---|---|---|
| `APIC()` (default) | 1, x, y, z | affine transfer |
| `PolyPIC()` | 1, x, y, z, xy, xz, yz, Gx, Gy, Gz | 2nd order, `QuadraticSpline` only |

`PolyPIC` uses a per-axis basis {1, ρ, G(ρ) = ρ² − aρ − ¼} with a = t(1−4t²), which is orthogonal at the stencil of the particle. It is rebuilt at the new stencil in the P2G, so the higher modes carry no momentum or angular momentum (both stay exact). The G modes are damped by the parameter-free minimal rule c_G ← c_G · min(1, √(ν₂(t)/ν₂(t′))): the transfer never creates energy, and particles at rest are not damped at all.

With `heating = true` (for both schemes), the kinetic energy lost by the transfer is added to the internal energy `e` of the particles. That covers the G2P projection, the G-mode damping and the P2G mixing at nodes shared by several particles or bodies (contact). Materials without an internal energy (e.g. `NeoHookean`) cannot take up the heat (a warning is printed). `energy_budget(model)` returns the kinetic, internal, elastic and pending energy and their sum. With heating, that sum is conserved by the transfer itself. The heat terms are evaluated relative to reference velocities, so they stay accurate in `Float32` at high speed.

## Contact

Without a contact algorithm all bodies share one grid. Where their stencils overlap they get one common velocity, i.e. they stick together. A contact algorithm gives every body its own velocity field:

```julia
setup = SimulationSetup(dx = 0.1, t_max = 1.0, contact = BardenhagenContact(μ = 0.3))
```

| Contact | Notes |
|---|---|
| `NoContact()` (default) | one shared grid, bodies stick together |
| `BardenhagenContact(; μ = 0.0, normals = SplineMassGradient())` | multi-velocity fields (Bardenhagen et al. 2000), Coulomb friction μ (`0`: frictionless, `Inf`: no slip) |

With a contact algorithm, `build_mpm_model` creates a `MultiFieldGrid`: one `DenseGrid` / `SparseGrid` per body with the same origin and node spacing. Every particle set reads from and scatters into the field of its body. After the kick, the contact compares the fields node by node: where a body approaches the rest of the node (normal n_b ∝ 2∇m_b − Σ∇m), its normal relative velocity is removed and the slip is reduced by Coulomb friction. Separating or sliding bodies are free. The corrections are equal and opposite impulses at the same node, so momentum and angular momentum stay exact. With `heating = true` the kinetic energy lost at the contact is added to the internal energy of the particles, like the transfer losses.

The mass gradient ∇m of the normals comes from

| `normals` | Notes |
|---|---|
| `SplineMassGradient()` (default) | gradient of the B-spline interpolant of the nodal masses, only at contact nodes: no extra cost in the P2G, best normals on curved surfaces |
| `ParticleMassGradient()` | Σ m_p ∇N_I scattered by the P2G (as in the paper), slightly sharper at edges, ~1/3 more P2G work |

Bodies that should stay welded together (e.g. the parts of a multi-material projectile) can share a field with `contact_groups`:

```julia
setup = SimulationSetup(dx = 0.1, t_max = 1.0, contact = BardenhagenContact(), contact_groups = (1, 1, 2))
```

### Fracture contact

`FractureContact` is a contact for impact and fragmentation. Every contact group gets up to three fields: base (intact), crack side and dust (completely damaged particles). A particle chooses its field per node of its stencil; the choice is stored as a 2-bit mask per stencil node and the next G2P reads exactly those fields. At every node all field pairs are corrected together by projected Gauss-Seidel with momentum conserving pair impulses (for two fields this is the Bardenhagen correction) and Coulomb friction per kind of pair.

```julia
setup = SimulationSetup(dx = 1e-3, t_max = 1e-4, grid_type = SparseGrid,
                        contact = FractureContact(μ_body = 0.0, μ_crack = 0.6, μ_dust = 0.6))
```

| Option | Effect |
|---|---|
| `split = true` | intact particles at damaged nodes (largest damage ≥ `D_split`) go to the crack side field if ∇D_p · ∇D_I < 0 (Homel & Herbold 2017); ∇D_I is the gradient of the particle with the largest \|∇D\| at the node |
| `dust = true` | completely damaged particles (`is_fractured`) get their own field |
| `split = false, dust = false` | one field per group: pair contact of the bodies only |
| `min_frac`, `max_iter`, `tol` | a field takes part at a node above `min_frac` of the node mass; PGS sweeps and tolerance |

Only a crack side field separates narrow cracks: with one field or a dust field only, the two flanks of a crack thinner than a stencil still share nodes and stay bound. The field choice is one step late (it uses the damage of the step start, so the tiles of the dust and crack side fields can be activated beforehand); in the first step of a new crack, before any particle gradient is known, the gradient of the nodal damage field orients the crack. Damage data are only kept with `split = true`; intact particles in the base field scatter nothing extra.

A `DenseGrid` needs the memory of one dense grid per field; a `SparseGrid` field only holds the tiles of its own bodies. Known limitations of the plain algorithm: contact is detected as soon as the stencils overlap (up to about one cell early), and the normals come from the mass gradient. With an export, every field is its own grid block (`grid/Field{f}`).

## Tests
 
```bash
julia --project test/runtests.jl
```
 
## License
 
This project is licensed under the [GNU General Public License v3.0](LICENSE).