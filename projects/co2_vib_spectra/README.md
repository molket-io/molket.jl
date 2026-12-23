# CO2 vibrational spectra on a quantum computer with MolKet.jl

Vibrational eigenvalues, transition frequencies and wave functions of CO2 along
the symmetric-stretch normal coordinate Q1, with the monomer Hamiltonian and
sinc-DVR of the MC-DWBA paper (Selim, Christianen, van der Avoird, Groenenboom,
J. Chem. Phys. 155, 034105 (2021)), solved with VQE / VQD.

Julia counterpart of the Python/Qiskit project `vib_spectra_qc`; both give the
same numbers.

## Method

1. `H = -ħ²/(2μ) d²/dQ² + j(j+1)/(2 I(Q)) + V_CO2(Q)`, `μ = Σ c_i² m_i`,
   `I(Q) = Σ m_i (z_i^e + c_i Q)²` (`co2_mode(:nu1)`).
2. Sinc-DVR on `2^n` grid points (`dvr_hamiltonian`, `dvr_solve` = classical reference).
3. Grid point `i` ↔ qubit basis state `|i>`; Pauli decomposition (`pauli_decompose`:
   47 terms, 9 measurement groups for 4 qubits).
4. VQE for v = 0, VQD for v = 1, 2, … with the Ry/CX ansatz (16 parameters, 9 CX),
   L-BFGS with parameter-shift gradients (`vqd(...; optimizer=:lbfgs)`).
5. Energies and `|χ_v(Q)|²` measured on a backend.

Everything except the plots is library code inside MolKet (`MK_SincDVR`,
`MK_Optimize`, `MK_VQE`, `MK_Pauli`, `MK_Qiskit`); this folder only holds the
driver `run_co2_nu1.jl` and the figures `co2_plots.jl`.

## Run (from the root of molket.jl)

```bash
julia --project=projects/co2_vib_spectra -e 'using Pkg; Pkg.instantiate()'    # once
julia --project=projects/co2_vib_spectra projects/co2_vib_spectra/run_co2_nu1.jl
```

| `--backend` | what runs the circuits | needs |
|---|---|---|
| `statevector` (default) | MolKet state-vector simulator, exact | — |
| `shots` | MolKet sampler: shot noise, no device noise | — |
| `noisy` | Qiskit Aer with the noise model of an IBM device (`--backend-name FakeSherbrooke`) | Python + Qiskit |
| `ibm` | IBM Quantum hardware (`--backend-name ibm_xxx`, default least busy) | Python + Qiskit + IBM account |

`--mode evaluate` (default) optimises the circuits on the ideal simulator and
measures energies and densities on the backend in one batch (30 circuits for
3 states). `--mode optimize` runs the VQD loop itself on the backend (SPSA,
warm-started from the ideal parameters; `--cold-start` for a random start):
every cost evaluation is a batch of circuits, so bound it with `--maxiter`.

Other options: `--n-qubits`, `--n-states`, `--j 0,2,4`, `--reps`, `--beta`,
`--shots`, `--seed`, `--outdir`, `--no-plots`.

### Qiskit bridge (noisy / ibm)

Point MolKet to a Python that has `qiskit`, `qiskit-aer`, `qiskit-ibm-runtime`
(`python/requirements.txt`):

```bash
export MOLKET_PYTHON=/path/to/venv/bin/python
```

For IBM hardware save your account once with
`QiskitRuntimeService.save_account(...)` or set `QISKIT_IBM_TOKEN`; the token is
never stored in this project.

## Your ab initio potential

Default: harmonic `V = ½ k Q²`, `k = 0.06855 E_h a0⁻²` (1346.1 cm⁻¹). For the
29-point CCSD(T) scan, give a two-column text file `Q  V(Q)` (`#` comments;
absolute energies are fine, the minimum is subtracted):

```bash
julia --project=projects/co2_vib_spectra projects/co2_vib_spectra/run_co2_nu1.jl --potential-file data/co2_q1_ccsdt.dat --potential-unit hartree
```

## Output

`results/<backend>[_<mode>]/`: `levels_j*.txt`, `results_j*.json` (energies,
circuit parameters, wave functions, measured probabilities, IBM job ids),
`wavefunctions_j*.png`, `spectrum_j*.png`, `convergence_j*.png`.

## Notes

* ν1 is IR-inactive (Raman-active): the "spectrum" is the level spacings; the
  `<v|Q|v'>` matrix elements are printed.
* The error bar of a measured energy is the shot-noise estimate
  `sqrt(Σ c_P² (1 − <P>²)/shots)`; it does not include device noise.
* The DVR spectrum spans ~24 000 cm⁻¹, so shot noise alone is ~60 cm⁻¹ at 4096
  shots and device noise shifts levels by several hundred cm⁻¹.
