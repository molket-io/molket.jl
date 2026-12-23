# MolKet.jl

**Quantum circuit simulation and quantum algorithms for chemistry, in Julia — with a bridge to Qiskit and IBM quantum computers.**

© MolKet 2023–2026, Taha Selim and Alain Chancé, MIT License · Updated and maintained by Taha Selim · [www.molket.io](https://www.molket.io/)

---

MolKet.jl provides

* a **state-vector simulator**: quantum registers in the big-endian (textbook) or little-endian (Qiskit) convention, a library of gates, (multi-)controlled gates, measurements and samplers, built on the sparse tensor library `QTensor`;
* a **chemistry library**: bosonic ladder operators, harmonic-oscillator basis and wave functions, normal-coordinate operators, Hamiltonian diagonalisation, special polynomials, Gauss quadratures, spherical harmonics, hydrogen wave functions, the He–CO₂ potential energy surface;
* **vibrational spectroscopy** (`MK_VibSpectra`): anharmonic Hamiltonians, levels, IR/Raman stick and broadened spectra, mapping to qubits (binary and unary encodings);
* **quantum algorithms**: Pauli decomposition and measurement grouping (`MK_Pauli`), VQE and VQD (`MK_VQE`);
* a **Qiskit bridge** (`MK_Qiskit`): run any MolKet circuit on Qiskit simulators, noisy models of IBM devices or IBM Quantum hardware, and bring counts, state vectors and expectation values back to Julia — in MolKet's conventions — to continue the analysis (readout-error mitigation, energies, spectra, …).

## Installation

```julia
using Pkg
Pkg.develop(url="https://github.com/molket-io/molket.jl")   # or Pkg.develop(path="path/to/molket.jl")
using MolKet
```

Julia ≥ 1.9. Plots.jl is optional (`using Plots` activates the plotting functions).

**Optional**

* Qiskit bridge — any Python ≥ 3.9 with
  ```bash
  pip install -r python/requirements.txt     # qiskit, qiskit-aer, qiskit-ibm-runtime
  ```
  Select the interpreter with `ENV["MOLKET_PYTHON"] = "/path/to/python"` if it is not the default `python3`.
* He–CO₂ potential — a Fortran compiler (`gfortran`); the library is compiled automatically on first use.

## Quick start

```julia
using MolKet

qc = qc_init(3)                          # |000>, big-endian: |q0 q1 q2>
op(qc, q.H, 0)                           # Hadamard on q0
op(qc, q.X, 1; q1_control=0)             # CNOT q0 -> q1
op(qc, q.Ry, 2; theta=pi/3)              # parametrised gate
op(qc, q.X, 2; q1_control=0, q2_control=1)   # Toffoli
show_statevector(qc)
counts = sample_counts(qc, 1000)         # shots
```

### Conventions

| `qc_init(n; big_endian=...)` | basis label | state vector |
|---|---|---|
| `true` (default) | `|q0 q1 … q_{n-1}⟩` | textbook ordering |
| `false` | `|q_{n-1} … q1 q0⟩` | identical to Qiskit |

### Vibrational spectrum of the CO₂ symmetric stretch

```julia
c  = vib_constants_qcan(h=0.24379, g1=-0.0030609, t111=0.30667, u1111=0.31927)
H  = H_vib1D(32; omega=c.omega, g=c.g, t=c.t, u=c.u)       # Eh, harmonic-oscillator basis
lv = vib_levels(H); print_vib_levels(lv)                    # fundamental 1348.16 cm⁻¹
lines = ir_transitions(lv.E, lv.V; T=300, weight=:raman)    # stick spectrum
Hq, terms, nq = qubit_hamiltonian(H_vib1D(8; omega=c.omega, g=c.g, t=c.t, u=c.u))  # 3 qubits
res = vqd(terms, nq, 4)                                     # VQE + deflation, 4 lowest levels
```

### Running on Qiskit / IBM Quantum

```julia
qiskit_statevector(qc) ≈ qc.state_vector                  # exact cross-check
qiskit_counts(qc; backend="aer", shots=4096)              # Qiskit Aer, MolKet labels
E, σ, _ = qiskit_estimate(res.circuits[1], terms; backend="fake:FakeManilaV2")  # noisy device model

# IBM Quantum hardware (ENV["QISKIT_IBM_TOKEN"] or a saved account)
job = submit_qiskit(res.circuits; mode="estimate", observables=terms, backend="ibm:least_busy")
r   = retrieve_qiskit(job.job_id, res.circuits; kind="estimate")   # later, back in Julia
```

## Examples

| notebook | content |
|---|---|
| [`01_get_started`](examples/01_get_started.ipynb) | registers, conventions, gates, measurements, shots |
| [`02_teleportation`](examples/02_teleportation.ipynb) | teleportation protocol, deferred measurement |
| [`03_vqe_basics`](examples/03_vqe_basics.ipynb) | expectation values, shot noise, VQE |
| [`04_vibrational_spectra_CO2`](examples/04_vibrational_spectra_CO2.ipynb) | **CO₂ vibrational spectrum: classical reference → qubits → VQE/VQD → Qiskit (Aer, noisy, IBM) → spectrum in Julia** |
| [`05_qiskit_bridge`](examples/05_qiskit_bridge.ipynb) | the MolKet ⇄ Qiskit bridge in detail |
| [`06_HeCO2_potential`](examples/06_HeCO2_potential.ipynb) | He–CO₂(ν₂) 4D potential energy surface |
| [`07_ML_wavefunction_surrogates`](examples/07_ML_wavefunction_surrogates.ipynb) | neural-network surrogates of vibrational wave functions (needs Flux.jl) |
| [`08_HeCO2_RBF_surrogate`](examples/08_HeCO2_RBF_surrogate.ipynb) | RBF surrogates of the He–CO₂ potential (needs Flux.jl) |

The notebooks activate `examples/Project.toml` themselves. Old scripts that `include("molket.jl")` keep working.

## Documentation

* [`docs/src`](docs/src/index.md): user guide (circuits, chemistry, vibrational spectra, Qiskit bridge, API);
* every function has a docstring: `?op`, `?run_qiskit`, `?H_vib1D`, …;
* [`CHANGELOG.md`](CHANGELOG.md): the bugs fixed in version 0.3.

## Package layout

```
src/            MolKet.jl (main module), conventions, constants, gates, QTensor, circuits,
                measurements, MK_Pauli, MK_VQE
src/chemistry/  operators, HO basis, Hamiltonians, polynomials, quadratures, harmonics,
                MK_VibSpectra, MK_HeCO2pot
src/qiskit/     MK_Qiskit (Julia side of the bridge)
python/         molket_qiskit_runner.py (Qiskit side of the bridge), requirements.txt
ext/            MolKetPlotsExt (plots, loaded with `using Plots`)
lib_potential/  He–CO₂ potential (Fortran) and reference data
lib_MLtest/     neural-network surrogates (Flux.jl, optional)
examples/       notebooks
test/           test suite (`julia --project test/runtests.jl`)
```

## Tests

```bash
julia --project -e 'using Pkg; Pkg.test()'
```

The Qiskit tests compare MolKet and Qiskit state vectors, counts and energies in both conventions; they run when Qiskit is installed (`MOLKET_SKIP_QISKIT=1` skips them).

## Authors

* **Taha Selim** — author, maintainer (tahaselim@molket.io)
* **Alain Chancé** — author (alain.chance@molket.com)

Each function keeps its original author(s) in its header; functions updated in version 0.3 carry the line *Updated and maintained by: Taha Selim*.

The authors thank Prof. Gerrit C. Groenenboom for the useful discussions and ideas in the beginning of the development of MolKet, and the users of the package for their feedback.

## License

MIT — see [LICENSE](LICENSE).
