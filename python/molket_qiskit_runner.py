#!/usr/bin/env python3
"""
MolKet <-> Qiskit runner
========================

Executes circuits exported by MolKet.jl (``MolKet.MK_Qiskit``) with Qiskit and
writes the results back as JSON, so the analysis can continue in Julia.

    python molket_qiskit_runner.py job.json result.json

Backends (``"backend"`` field of the job):

* ``statevector``            exact simulation (qiskit.quantum_info / StatevectorSampler)
* ``aer`` | ``aer_simulator`` Qiskit Aer shot-based simulator (noise free)
* ``fake:<FakeBackendV2>``   Aer simulator with the noise model of an IBM fake
                             backend, e.g. ``fake:FakeManilaV2`` (needs qiskit-ibm-runtime)
* ``ibm:<backend_name>``     IBM Quantum hardware via Qiskit Runtime
                             (``ibm:least_busy`` picks the least busy device)

Modes (``"mode"`` field): ``counts``, ``statevector``, ``estimate`` (Pauli
observables), ``retrieve`` (fetch the result of a previously submitted IBM job).

© MolKet 2026, MIT License — www.molket.io
Author: Taha Selim, Nov 2026. Maintained by: Taha Selim.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

import numpy as np

RUNNER_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# circuit construction
# ---------------------------------------------------------------------------
def _matrix(m):
    return np.array([[complex(re, im) for (re, im) in row] for row in m], dtype=complex)


def build_circuit(spec: dict, n_qubits: int, measure_default):
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    from qiskit.circuit import library as lib
    from qiskit.circuit.library import UnitaryGate

    qreg = QuantumRegister(n_qubits, "q")
    qc = QuantumCircuit(qreg, name=spec.get("name", "molket"))

    if spec.get("init_state") is not None:
        vec = np.array([complex(re, im) for (re, im) in spec["init_state"]])
        qc.initialize(vec / np.linalg.norm(vec), qreg)

    fixed = {
        "id": lib.IGate, "x": lib.XGate, "y": lib.YGate, "z": lib.ZGate,
        "h": lib.HGate, "s": lib.SGate, "sdg": lib.SdgGate, "t": lib.TGate,
        "tdg": lib.TdgGate, "sx": lib.SXGate,
    }
    for ins in spec["instructions"]:
        name, qubits = ins["name"], list(ins["qubits"])
        nc = int(ins.get("ncontrols", 0))
        p = ins.get("params", {}) or {}
        th, ph, la = p.get("theta"), p.get("phi"), p.get("lambda")
        gate = None
        if name in fixed:
            gate = fixed[name]()
        elif name == "rx" and th is not None:
            gate = lib.RXGate(th)
        elif name == "ry" and th is not None:
            gate = lib.RYGate(th)
        elif name == "rz" and (th is not None or la is not None):
            gate = lib.RZGate(th if th is not None else la)
        elif name == "p" and (la is not None or th is not None):
            gate = lib.PhaseGate(la if la is not None else th)
        elif name == "u":
            gate = lib.UGate(th or 0.0, ph or 0.0, la or 0.0)
        if gate is None:  # user gate or unknown name: use the recorded matrix
            gate = UnitaryGate(_matrix(ins["matrix"]), label=name)
        if nc > 0:
            gate = gate.control(nc)
        qc.append(gate, [qreg[k] for k in qubits])

    measure = spec.get("measure", measure_default)
    if measure:
        mq = list(range(n_qubits)) if measure == "all" else list(measure)
        creg = ClassicalRegister(len(mq), "c")
        qc.add_register(creg)
        qc.measure([qreg[k] for k in mq], creg)
    return qc


def _observable(terms):
    from qiskit.quantum_info import SparsePauliOp
    return SparsePauliOp.from_list([(lab, complex(re, im)) for (lab, re, im) in terms])


# ---------------------------------------------------------------------------
# backends
# ---------------------------------------------------------------------------
def _ibm_service(job):
    from qiskit_ibm_runtime import QiskitRuntimeService
    ibm = job.get("ibm", {}) or {}
    kw = {}
    token = os.environ.get(ibm.get("token_env", "QISKIT_IBM_TOKEN"))
    if token:
        kw["token"] = token
    for key in ("channel", "instance", "name"):
        if ibm.get(key):
            kw[key] = ibm[key]
    return QiskitRuntimeService(**kw)


def _ibm_backend(job, service):
    name = job["backend"].split(":", 1)[1]
    if name in ("", "least_busy"):
        return service.least_busy(operational=True, simulator=False,
                                  min_num_qubits=job["n_qubits"])
    return service.backend(name)


def _local_backend(backend: str, seed):
    from qiskit_aer import AerSimulator
    if backend in ("aer", "aer_simulator"):
        return AerSimulator(seed_simulator=seed)
    if backend.startswith("fake:"):
        import qiskit_ibm_runtime.fake_provider as fp
        fake = getattr(fp, backend.split(":", 1)[1])()
        return AerSimulator.from_backend(fake, seed_simulator=seed)
    raise ValueError(f"unknown backend {backend!r}")


def _counts_from_pub(pub_result):
    data = pub_result.data
    reg = "c" if hasattr(data, "c") else list(data.keys())[0]
    return dict(getattr(data, reg).get_counts())


# ---------------------------------------------------------------------------
# modes
# ---------------------------------------------------------------------------
def run(job: dict) -> dict:
    import qiskit
    from qiskit import transpile

    backend = job.get("backend", "statevector")
    mode = job.get("mode", "counts")
    shots = int(job.get("shots", 4096))
    seed = job.get("seed")
    opt = int(job.get("optimization_level", 1))
    n = int(job["n_qubits"])
    out: dict[str, Any] = {"backend": backend, "mode": mode, "shots": shots,
                           "qiskit_version": qiskit.__version__,
                           "runner_version": RUNNER_VERSION}

    if mode == "retrieve":
        service = _ibm_service(job)
        rjob = service.job(job["job_id"])
        res = rjob.result()
        out["job_id"] = job["job_id"]
        out["status"] = str(rjob.status())
        if job.get("kind", "counts") == "estimate":
            out["expectation_values"] = [np.atleast_1d(r.data.evs).real.tolist() for r in res]
            out["std_errors"] = [np.atleast_1d(r.data.stds).real.tolist() for r in res]
        else:
            out["counts"] = [_counts_from_pub(r) for r in res]
        return out

    want_measure = "all" if mode == "counts" else None
    circuits = [build_circuit(c, n, want_measure) for c in job["circuits"]]
    out["depths"] = [c.depth() for c in circuits]

    # -------------------------------------------------- exact state vector
    if mode == "statevector":
        from qiskit.quantum_info import Statevector
        out["statevectors"] = [[[z.real, z.imag] for z in Statevector(c).data] for c in circuits]
        return out

    # -------------------------------------------------- counts
    if mode == "counts":
        if backend == "statevector":
            from qiskit.primitives import StatevectorSampler
            res = StatevectorSampler(seed=seed).run(circuits, shots=shots).result()
            out["counts"] = [_counts_from_pub(r) for r in res]
            return out
        if backend.startswith("ibm:"):
            from qiskit_ibm_runtime import SamplerV2
            from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
            service = _ibm_service(job)
            dev = _ibm_backend(job, service)
            pm = generate_preset_pass_manager(optimization_level=opt, backend=dev)
            isa = [pm.run(c) for c in circuits]
            out["transpiled_depths"] = [c.depth() for c in isa]
            sampler = SamplerV2(mode=dev)
            rjob = sampler.run(isa, shots=shots)
            out["job_id"], out["backend"] = rjob.job_id(), "ibm:" + dev.name
            if not job.get("wait", True):
                out["status"] = "submitted"
                return out
            res = rjob.result()
            out["status"] = "done"
            out["counts"] = [_counts_from_pub(r) for r in res]
            return out
        sim = _local_backend(backend, seed)
        tc = transpile(circuits, sim, optimization_level=opt, seed_transpiler=seed)
        out["transpiled_depths"] = [c.depth() for c in tc]
        res = sim.run(tc, shots=shots).result()
        out["counts"] = [dict(res.get_counts(i)) for i in range(len(tc))]
        return out

    # -------------------------------------------------- expectation values
    if mode == "estimate":
        obs = [_observable(t) for t in job["observables"]]
        precision = job.get("precision") or 1.0 / np.sqrt(shots)
        if backend == "statevector":
            from qiskit.primitives import StatevectorEstimator
            res = StatevectorEstimator().run(list(zip(circuits, obs))).result()
        elif backend.startswith("ibm:"):
            from qiskit_ibm_runtime import EstimatorV2
            from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
            service = _ibm_service(job)
            dev = _ibm_backend(job, service)
            pm = generate_preset_pass_manager(optimization_level=opt, backend=dev)
            isa = [pm.run(c) for c in circuits]
            pubs = [(c, o.apply_layout(c.layout)) for c, o in zip(isa, obs)]
            est = EstimatorV2(mode=dev)
            est.options.default_shots = shots
            if job.get("resilience_level") is not None:
                est.options.resilience_level = int(job["resilience_level"])
            rjob = est.run(pubs)
            out["job_id"], out["backend"] = rjob.job_id(), "ibm:" + dev.name
            if not job.get("wait", True):
                out["status"] = "submitted"
                return out
            res = rjob.result()
            out["status"] = "done"
        else:
            from qiskit.primitives import BackendEstimatorV2
            from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
            sim = _local_backend(backend, seed)
            pm = generate_preset_pass_manager(optimization_level=opt, backend=sim,
                                              seed_transpiler=seed)
            isa = [pm.run(c) for c in circuits]
            pubs = [(c, o.apply_layout(c.layout)) for c, o in zip(isa, obs)]
            est = BackendEstimatorV2(backend=sim, options={"seed_simulator": seed})
            res = est.run(pubs, precision=precision).result()
        out["expectation_values"] = [np.atleast_1d(r.data.evs).real.tolist() for r in res]
        out["std_errors"] = [np.atleast_1d(r.data.stds).real.tolist() for r in res]
        return out

    raise ValueError(f"unknown mode {mode!r}")


def main(argv):
    if len(argv) == 2 and argv[1] == "--check":
        import qiskit
        info = {"qiskit": qiskit.__version__, "runner_version": RUNNER_VERSION}
        for mod in ("qiskit_aer", "qiskit_ibm_runtime"):
            try:
                info[mod] = __import__(mod).__version__
            except Exception:  # noqa: BLE001
                info[mod] = None
        print(json.dumps(info))
        return 0
    if len(argv) != 3:
        print(__doc__)
        return 2
    with open(argv[1]) as fh:
        job = json.load(fh)
    t0 = time.time()
    try:
        out = run(job)
        out["ok"] = True
    except Exception as exc:  # noqa: BLE001  report every error to Julia
        import traceback
        out = {"ok": False, "error": f"{type(exc).__name__}: {exc}",
               "traceback": traceback.format_exc()}
    out["elapsed_s"] = time.time() - t0
    with open(argv[2], "w") as fh:
        json.dump(out, fh)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
