# Qiskit bridge

```
MolKet circuit ─▶ JSON ─▶ python/molket_qiskit_runner.py ─▶ Qiskit (statevector | Aer | fake IBM backends | IBM Quantum)
      ▲                                                                       │
      └──────────── QiskitResult in MolKet conventions ◀──────────────────────┘
```

Install `pip install -r python/requirements.txt`; select the interpreter with
`ENV["MOLKET_PYTHON"]` if needed; check with `qiskit_check()`.

## Running

```julia
r = run_qiskit(circuits; mode="counts", backend="aer", shots=4096, measure=:all)
r = run_qiskit(circuits; mode="statevector")
r = run_qiskit(circuits; mode="estimate", observables=terms, backend="fake:FakeManilaV2")
```

| backend | |
|---|---|
| `"statevector"` | exact |
| `"aer"` | Qiskit Aer, shots, noise free |
| `"fake:<FakeBackendV2>"` | Aer with the noise model of an IBM device (`qiskit_ibm_runtime.fake_provider`) |
| `"ibm:<device>"`, `"ibm:least_busy"` | IBM Quantum hardware (Qiskit Runtime Sampler/Estimator V2) |

Shortcuts: `qiskit_counts`, `qiskit_statevector`, `qiskit_estimate`,
`qiskit_energy_from_counts` (energy computed in Julia from raw counts).

## Conventions

MolKet qubit `k` is Qiskit qubit `k`. State vectors are bit-reversed for big-endian circuits;
count labels are returned as `qc.q_bits` labels (or, with `measure=[k1, k2, …]`, listing the
measured qubits in that order). Pauli labels are converted with `to_qiskit_label`.

## IBM Quantum hardware

```julia
ENV["QISKIT_IBM_TOKEN"] = "<API key>"          # or QiskitRuntimeService.save_account(...)
job = submit_qiskit(circuits; mode="estimate", observables=terms,
                    backend="ibm:least_busy", shots=8192, resilience_level=1,
                    ibm_instance="<CRN>")
r = retrieve_qiskit(job.job_id, circuits; kind="estimate")
```

## Post-processing in Julia

```julia
A = readout_calibration(n; backend="fake:FakeManilaV2")
counts_mitigated = mitigate_counts(counts, A, qc.q_bits)
E, values = energy_from_counts([counts_g1, counts_g2, …], qwc_groups(terms))
```

`to_qasm(qc)` exports named gates to OpenQASM 2.
