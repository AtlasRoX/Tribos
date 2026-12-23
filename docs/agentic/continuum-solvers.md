# Continuum solvers: 3D geometry, stress, flow and circuits

Tribos can build a parametric 3D part, mesh it, solve a stress or flow problem on it, and simulate an analog circuit.
Deterministic gates decide whether the result may be called verified. A language model writes the specification of a
study. It does not write the CAD script, the solver input or the verdict.

Code: `tribos/continuum/` (studies), `tribos/verify/physical.py` (gates), `tribos/extensions/continuum.py` (chat tools),
`tribos/agentic/research/continuum.py` (research tests).

## What each study does

| Study | Tool | Programs | Model of the physics |
|---|---|---|---|
| Geometry | `continuum_build_geometry` | CadQuery | Boxes, cylinders, extrusions, holes and hole patterns, fillets, chamfers, shells; parts and assemblies |
| Stress | `continuum_run_fea` | Gmsh, CalculiX | One part, linear elastic, small displacements, static. No contact, buckling or plasticity |
| Flow | `continuum_run_cfd` | Gmsh, OpenFOAM | Steady, incompressible, constant properties. Laminar or k-omega SST; temperature in laminar flow only |
| Circuit | `continuum_run_circuit` | ngspice | Operating point, DC sweep, AC, transient. Simple device models, no foundry models |

## Installation

The solvers are optional. They are not in the desktop installer, the API image or the Python package. They live in a
container image of their own:

```bash
docker build -f docker/Dockerfile.continuum -t tribos-continuum:local .
```

Podman works the same way. On Windows, Docker Desktop or a running Podman machine is needed. With the image in place no
setting has to change.

| `TRIBOS_CONTINUUM_BACKEND` | Where the programs run |
|---|---|
| `auto` (default), `container` | In the image named by `TRIBOS_CONTINUUM_IMAGE` |
| `local` | On this computer, without network isolation. For development only, and never chosen automatically |
| `off` | Nowhere |

For `local`, run Tribos from a development environment of its own in which `docker/continuum-requirements.txt` is also
installed, and put `ccx`, `ngspice`, `simpleFoam`, `gmshToFoam` and `checkMesh` on `PATH`. On Windows `ngspice` must be
the console build.

The limits on time, memory, processors and disk are the other `TRIBOS_CONTINUUM_*` settings in
[configuration.md](../configuration.md).

### When a solver is missing

The status is `solver_unavailable`, with the reason and no numbers. No study is ever replaced by an estimate:

- the chat tool fails, and tells the writer that nothing was computed;
- a research test is blocked after one attempt, and its deliverable stays open.

## Isolation

Each job runs in a new container with `--network none`, a read-only root, no capabilities, `no-new-privileges`, the user
`nobody`, and limits on memory, processors, processes and disk. A wall-clock limit ends the container. The input
directory is mounted read-only, and the image is never pulled automatically.

The programs in the container come from Tribos (`tribos/continuum/drivers/`) or from the image. A specification holds only
typed fields: numbers with units, names from a fixed pattern, and formulas read by a small arithmetic parser. No text of a
model reaches a shell, a script or a solver as code.

## Specifications

The models are in `tribos/continuum/models.py` and `circuits.py`. Unknown fields are errors. Each physical value carries
its unit (`"12 mm"`, `"250 MPa"`), is converted to SI with Pint, and is refused when the unit does not fit or is missing.
Dimensions may be formulas of named parameters, for example `"width/2 - wall"`.

```json
{
  "geometry": {
    "parameters": {"length": "100 mm"},
    "parts": [{"name": "bar", "material": {"id": "al6061_t6"},
               "features": [{"kind": "box", "size": ["length", "10 mm", "10 mm"]}]}]
  },
  "mesh": {"element_size": "3 mm", "patches": [
    {"name": "root", "where": {"kind": "extreme", "side": "<X"}},
    {"name": "tip", "where": {"kind": "extreme", "side": ">X"}}]},
  "conditions": [{"kind": "fixed", "patch": "root"},
                 {"kind": "force", "patch": "tip", "force": ["0 N", "0 N", "-50 N"]}],
  "quantities": ["max_displacement"]
}
```

### How a model writes and corrects one

`tribos/continuum/author.py` gives the model the task and a short grammar of the specification, generated from the typed
models. The study then runs. When a gate fails, the model sees the failed checks and may correct the specification, up to
three runs in all.

After the first run these parts are fixed, so that a failed gate cannot be met by an easier problem:

- loads, supports, materials, fluid, requirements and tolerances;
- in a stress or flow study, the shape, once it was found to be a valid solid.

A correction that changes one of them is refused. Each accepted change is recorded with the result, and so is each value
the model had to assume.

## The gates

Each check compares one measured number with a limit. A specification may tighten a limit. It cannot loosen it beyond a
fixed bound, and a missing or non-finite value fails.

| Level | What is checked |
|---|---|
| L0 | The CAD program ended normally. Each part is one valid, closed solid with a positive volume and a finite bounding box. The exported surface is closed and encloses the same volume. The STEP file, read back, has the same volume within 1e-4 |
| L1 | No two parts overlap; stated clearances are kept. The design rebuilds with each parameter 5% smaller and larger. Through holes are open. Walls, holes and size respect the manufacturing rules |
| L2 | No element is inverted. Scaled Jacobian, skewness and, for flow, non-orthogonality are within limits. The mesh fills the volume. Every boundary group has faces |
| L3 | The solver ended normally without NaN or infinity. Residuals are below the tolerance. Forces and moments balance, or mass and energy, or the currents at each node |
| Refinement | The quantities asked for are computed on two or three meshes. The grid convergence index of the finest must be within the tolerance (5% by default) |

Tribos reads the meshes and solver files itself for these checks. For example, the force balance is computed from the
reaction forces and the loads, and Kirchhoff's current law from the raw waveforms. ngspice returns exit code 0 even when
its matrix is singular.

### Seals

| Seal | Needs |
|---|---|
| `geometry_valid` | L0 and L1 |
| `mesh_verified` | L0 to L2 |
| `solver_converged` | L0 to L3 on one mesh |
| `mesh_independent` | L0 to L3 and the refinement study |

A seal is never stored as a fact. It is worked out from the checks each time it is needed, so an edited status has no
effect. A higher seal is not given when a lower level fails.

A circuit has no geometry or mesh. It earns `solver_converged` from L3. Its study passes only when there is no error, no
simulation failure, and every stated requirement holds. There is no partial pass.

A person or a vision model may look at a picture and object, which removes the seals. Approval changes nothing.

## Where the results go

- **Files.** STEP, STL, drawings, meshes, solver input, results and logs stay in one directory per run, under
  `TRIBOS_CONTINUUM_DIR`. `result.json` lists each file with its size and SHA-256. The newest
  `TRIBOS_CONTINUUM_MAX_RUNS` runs are kept.
- **Prompts.** Only the compact result reaches a model: sizes, mass, element count, residuals, peak stress, requirements
  and failed checks. For a study without its seal the numbers are withheld.
- **Answers.** The verifier flags an answer that calls a result mesh independent, converged or watertight when no run
  earned that, or that says a solver ran when none did.
- **Result card.** The chat shows a picture, the values, the requirements and the checks.

### In a research project

A test of kind `continuum` names its study and its seal. The [judge](research-loop.md) works the seal out again and
accepts the finding only when it holds. A deliverable that such a test serves needs the same seal, so a hand calculation
cannot settle it. The finding's tier is `computed`.

The thesis lists the checks of every run in Appendix A. The reproducibility bundle holds the files of every run in
`continuum/<finding>/`, each compared with its SHA-256 first. Files that were deleted, changed or too large are named in
`MISSING.txt`.

## What a seal does not say

A seal is about the numerical solution of the stated problem. It does not say that the problem describes the real part.
Loads, supports, material data and the choice of model remain the engineer's responsibility. In particular:

- the peak stress at an ideally rigid support or a sharp inner corner is infinite in theory, so it never becomes mesh
  independent. Add a fillet, or ask for `max_von_mises_away_from_supports`;
- mesh independence says nothing about the error of a turbulence model, and the spacing of the first cells at a wall is
  not checked;
- a study with two meshes assumes the order of convergence; three meshes measure it.

## Tests

The normal suite needs no solver: stand-ins produce the solvers' files, and each gate has tests in which it must fail.
The tests marked `integration` run the real programs against textbook answers. They use the container image if it exists.
Otherwise set `TRIBOS_TEST_SOLVER_PYTHON` to a Python that has CadQuery and Gmsh, and `TRIBOS_TEST_SOLVER_PATH` to the
folders of the other programs.

```bash
uv run pytest -q tests/continuum tests/verify
uv run pytest -q -m integration tests/continuum
```

`.github/workflows/continuum.yml` builds the image and runs the integration tests when the solver code changes.
