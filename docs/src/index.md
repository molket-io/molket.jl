# MolKet.jl

*Quantum circuit simulation and quantum algorithms for chemistry — with a bridge to Qiskit and IBM quantum computers.*

© MolKet 2023–2026, MIT License. Authors: Taha Selim and Alain Chancé. Updated and maintained by: Taha Selim.

## Contents

* [Quantum circuits](circuits.md) — registers, conventions, gates, measurements, samplers
* [Chemistry library](chemistry.md) — operators, harmonic-oscillator basis, Hamiltonians, special functions, He–CO₂ potential
* [Vibrational spectra](vibrational_spectra.md) — anharmonic Hamiltonians, spectra, qubit encodings, VQE/VQD
* [Qiskit bridge](qiskit_bridge.md) — running MolKet circuits on Qiskit and IBM Quantum
* [API reference](api.md)

## Installation

```julia
using Pkg
Pkg.develop(url="https://github.com/molket-io/molket.jl")
using MolKet
```

Optional: `using Plots` (plots), `pip install -r python/requirements.txt` (Qiskit bridge),
`gfortran` (He–CO₂ potential).

## Module map

| module | content |
|---|---|
| `conventions`, `constants` | qubit ordering defaults, tolerances, unit conversions (`cm1`, `Ang`, `amu`, …) |
| `quantum_gates` | the gate collection `q` |
| `QTensor` | sparse Kronecker constructors of (multi-)controlled operators |
| `quantum_circuit` | `qc_init`, `op`, state vectors |
| `measurements` | projective measurements, samplers, counts, reduced density matrices |
| `MK_Pauli` | Pauli strings, decomposition, grouping, energies from counts |
| `MK_VQE` | ansatz, Nelder–Mead, VQE, VQD |
| `MK_bosonicOp`, `MK_Hqladder`, `MK_Heig`, `HO_WFs`, `HamiltonianPrint`, `MK_Hcoordinates` | vibrational chemistry building blocks |
| `MK_SpecialPolynomials`, `MK_GaussQuadratures`, `MK_SphericalHarmonics`, `hydrogen3D` | special functions |
| `MK_VibSpectra` | vibrational levels and spectra, qubit Hamiltonians |
| `MK_HeCO2pot` | He–CO₂(ν₂) potential energy surface |
| `MK_Qiskit` | Qiskit / IBM Quantum bridge |
