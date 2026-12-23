# Quantum circuits

## Registers and conventions

```julia
qc = qc_init(n; big_endian=true, c_sv=nothing, store_matrix=(n <= 10))
```

| convention | label of amplitude `i` | Kronecker order of an operator |
|---|---|---|
| big-endian (default) | `q0 q1 … q_{n-1}` = binary of `i-1` | `O_0 ⊗ O_1 ⊗ … ⊗ O_{n-1}` |
| little-endian | `q_{n-1} … q1 q0` = binary of `i-1` | `O_{n-1} ⊗ … ⊗ O_0` (Qiskit) |

Fields: `state_vector`, `q_bits` (labels), `q_states` (bit table), `instructions`
(applied gates), `qc_matrix` (whole circuit, optional), `op_table` (legacy table).

## Gates

`q` holds the gates (see `?q`):

* matrices: `q.II, q.X, q.Y, q.Z, q.H, q.S, q.S_dag, q.T, q.T_dag, q.SX`;
* functions: `q.Rx(θ)`, `q.Ry(θ)`, `q.Rz(θ)`, `q.P(λ)`, `q.U(theta=θ, phi=φ, lambda=λ)`;
* full two/three-qubit matrices: `q.CX`, `q.CY`, `q.CZ`, `q.CH`, `q.CRz`, `q.CRp`, `q.CU`,
  `q.C_U`, `q.Swap`, `q.XX`, `q.YY`, `q.ZZ`, `q.CCX`, `q.CSwap`.

Definitions follow Qiskit: `Rz(θ) = diag(e^{-iθ/2}, e^{iθ/2})`, `U(θ,φ,λ)` as Qiskit's `UGate`.

## Applying gates

```julia
op(qc, q.H, 0)                                   # single-qubit gate
op(qc, q.Rx, 1; theta=pi/4)                      # parametrised
op(qc, q.X, 1; q1_control=0)                     # CNOT
op(qc, q.X, 2; q1_control=0, q2_control=1)       # Toffoli
op(qc, M, 0)                                     # any 2x2 unitary matrix
op(qc, U, 0; user_gate=true)                     # full 2^n x 2^n unitary
qc_instructions(qc)                              # list the applied gates
```

Operators are built with `q_Tctrl(U, target, controls, n; big_endian)`:
`G = I + (|1⟩⟨1|_{c1} ⊗ … ⊗ |1⟩⟨1|_{ck}) ⊗ (U − I)_target` (sparse).

## Inspecting and measuring

| function | result |
|---|---|
| `show_statevector(qc)` | amplitudes and kets |
| `peek_states(qc)`, `probabilities(qc)` | probabilities |
| `z_measure(qc, k)`, `x_measure(qc, k)` | post-measurement states and probabilities (no collapse) |
| `measure_qubits(qc, qubits)` | collapse, returns `(qc, outcomes)` |
| `measure_state(qc, shots)` | sampled table (+ histogram with Plots) |
| `sample_counts(qc, shots; qubits)` | counts dictionary |
| `reduced_density_matrix(qc, keep)`, `state_fidelity` | subsystem analysis |
| `plot_counts(counts or [c1, c2])` | bar chart (Plots) |
