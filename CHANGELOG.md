# Changelog

## Unreleased — December 2026

Author: Taha Selim.

### New
* `MK_SincDVR`: sinc-DVR (Colbert–Miller) of 1D vibrational Hamiltonians along a normal
  coordinate with the rotational term `j(j+1)/(2I(Q))` — the CO₂ monomer Hamiltonian of the
  MC-DWBA paper (J. Chem. Phys. 155, 034105). CO₂ ν₁/ν₃ modes (`co2_mode`), harmonic and
  tabulated potentials (`HarmonicPotential`, `TabulatedPotential`, `read_potential`), natural
  cubic spline (`CubicSpline`), `dvr_hamiltonian`, `dvr_matrix`, `dvr_solve`,
  `dvr_wavefunction`, `dvr_transition_matrix`. With `2^n` grid points the DVR basis is the
  computational basis of `n` qubits.
* `MK_Optimize`: dependency-free `lbfgs`, `spsa`, `fd_gradient`.
* `MK_VQE`: `ry_cx_state` (fast real state vector of the ansatz), `parameter_shift_gradient`,
  `optimizer=:lbfgs` and warm starts in `vqe`/`vqd` (default unchanged), compute–uncompute
  `ry_cx_overlap_circuit` + `overlap_from_counts`, and `vqd_custom` (VQD loop with measured
  energies/overlaps: MolKet sampler, Qiskit noisy simulators, IBM hardware).
* `projects/co2_vib_spectra`: CO₂ symmetric-stretch levels, transition frequencies and wave
  functions with VQE/VQD (ideal, sampled, noisy IBM-device simulation, IBM hardware).

## 0.3.0 — November 2026

Updated and maintained by Taha Selim. The original authors of every function are kept in
the source; updated functions carry the line *Updated and maintained by: Taha Selim*.

### Package structure
* MolKet is now a standard Julia package: `Project.toml`, `src/`, `test/`, `ext/`, `docs/`.
* Every module is included **once** by `src/MolKet.jl`. Before, each file re-`include`d its
  dependencies, which created several incompatible copies of the same modules (e.g. three
  `quantum_gates`, two `QTensor`) and printed the "Load …" messages many times.
* Duplicated files removed (`QTensor.jl` at the root vs `lib_tensor/QTensor.jl`, two copies of
  the spherical harmonics and of the ASCII readers, `lib_qcircuit`, `quantum_gates_show.jl`).
* Plots.jl is an optional dependency (package extension `MolKetPlotsExt`).
* `molket.jl` at the root is kept as a compatibility loader for old scripts.

### Bugs fixed — quantum computing
| where | problem | fix |
|---|---|---|
| `QTensor.q_T2D`, `q_T4D` | the qubit convention was ignored (both branches of `q_T4D` identical): little-endian registers were stored in big-endian order with relabelled states, while `z_measure`/`x_measure` assumed the Qiskit order → the wrong qubit was measured | operators follow the convention; little-endian state vectors are identical to Qiskit's |
| `quantum_circuit.op` | used the global default convention instead of `qc.big_endian` | uses the circuit's convention |
| `op(...; user_gate=true)` | the state vector was never updated | fixed |
| `op` with `q2_control` | doubly-controlled gates (Toffoli) failed (`Op_tensor` returned `nothing`; `q_CU_T8D` was a stub) | general multi-controlled constructor `q_Tctrl` |
| `qU_prep` | keyword-only gates (`q.P`) were called positionally → `MethodError` | keyword then positional evaluation; `q.P(λ)` also works |
| `measurements.measure_state` | shots were assigned with intervals in the original order but labelled with the probability-sorted basis → counts attached to the wrong states (e.g. `(|00>+|10>)/√2` gave counts on `|01>`) | consistent cumulative distribution; returns the table |
| `z_measure`, `x_measure` | NaN states when an outcome had zero probability; default convention ignored the circuit | fixed |
| `measure_qubits` | always big-endian; outcomes not returned | uses `qc.big_endian`, returns `(qc, outcomes)` |
| `plot_bas4shots` | wrong start index of the last figure when `2^n` is not a multiple of 8 | fixed |
| `custom_functions.MK_sortrows` | `sortperm(A, dims=1)` returned column-wise indices, not the row permutation | row permutation |
| `quantum_gates.CH_gate` | used undefined `q_control`, `q_target` (`UndefVarError`) | arguments added |
| `quantum_gates.CRz_gate` | `exp(+iλ/2)` on both `|1x>` states (big-endian) | `diag(1, 1, e^{-iλ/2}, e^{iλ/2})` |
| `quantum_gates.Rz_gate` | returned the phase gate `P(θ)` (differs by a phase that matters once controlled) | standard `Rz(θ)` (as Qiskit); `q.P` unchanged |
| `quantum_gates.C_U_gate` | little-endian matrix not unitary (misplaced element) | fixed |
| `quantum_gates.CU_gate` | non-standard angles ("to be checked") | Qiskit `CU3` definition |
| unitarity checks | relative tolerance `1e-16` | absolute tolerance `1e-10` |
| `QTensor.q_tenop` | undefined variable `qubit_index` | implemented |

### Bugs fixed — chemistry library
| where | problem | fix |
|---|---|---|
| `MK_Hqladder.Qcan_p2/p3/p4` | normal-ordered expansions missed the commutator terms, e.g. `Q² = (a†² + 2a†a + 1 + a²)/2` lacked the `1` | exact matrix elements in any truncated basis (`Qcan_pn`) |
| `HO_WFs.HO_wfs1D` | all orders normalised with the factor of the highest order (norms 0.02, 0.04, 0.17, 1 for n = 0…3) | stable normalised recursion |
| `MK_Heig.H_1Dstruct` / `Heig` | complex Hamiltonians (from `a_Op`) failed (`V::Array{Float64}`) | Hermitian solver, generic types |
| `MK_Heig.prob_hoWFs` | undefined `gausslegendre`, `N`, `qnum_max` | Gauss–Hermite overlap check |
| `MK_GaussQuadratures` | scaled grid `re + x` instead of `re + x/α`; Laguerre quadrature was a stub | fixed / implemented (`gauss_*` aliases) |
| `hydrogen3D.psi_3Dhydrogen` | returned the 2D energy `-1/(2(n+½)²)` | `-1/(2n²)` |
| `MK_SphericalHarmonics.Ylm` | missing `(-1)^m` for negative `m` | fixed |
| CO₂ tutorial (`Hvib_MLdemo`) | 1/6 and 1/24 applied twice; quartic term dropped by a line break; frequency in cm⁻¹ used as hartree in `f(omega)` | `vib_constants_qcan`, `H_vib1D` |
| He–CO₂ notebooks | only a macOS/arm64 `.so`; angles passed in degrees to a routine expecting radians; `plot1D_heco2potv2` used undefined variables | `MK_HeCO2pot` (compiles the Fortran PES per platform), `heco2pot_grid1D` |

### New
* `MK_Qiskit` + `python/molket_qiskit_runner.py`: run MolKet circuits on Qiskit (statevector,
  Aer, IBM fake backends with noise, IBM Quantum hardware), asynchronous submit/retrieve,
  results converted back to MolKet conventions, OpenQASM 2 export, readout-error mitigation.
* `MK_VibSpectra`: anharmonic 1D Hamiltonians, unit conversion of force constants, levels,
  basis convergence, IR/Raman stick spectra with Boltzmann populations, line broadening,
  binary/unary qubit encodings.
* `MK_Pauli`: Pauli decomposition, expectation values, qubit-wise commuting groups,
  energies from counts.
* `MK_VQE`: hardware-efficient ansatz, Nelder–Mead, VQE, VQD, shot-based estimation.
* `MK_HeCO2pot`: portable interface to the He–CO₂(ν₂) potential.
* measurements: `sample_counts`, `marginal_counts`, `probabilities`, `counts_table`,
  `reduced_density_matrix`, `state_fidelity`, `plot_counts`.
* circuits: `qc.instructions`, `qc_instructions`, `gate_label`, `q.SX`, optional circuit matrix.
* test suite (118 tests), documentation, re-written example notebooks.
