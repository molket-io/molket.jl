module MK_Qiskit
# © MolKet 2026, MIT License — www.molket.io
# Bridge between MolKet.jl and Qiskit / IBM Quantum.
#
#   MolKet circuit ──export──▶ JSON ──▶ python/molket_qiskit_runner.py ──▶ Qiskit
#        ▲                                                              (Aer, fake
#        └────────── QiskitResult (counts / state vectors / ⟨P⟩) ◀──────  backends,
#                                                                         IBM QPUs)
# The results are converted back to MolKet's conventions (basis labels and
# state-vector ordering of the circuit), so the analysis continues in Julia
# with the usual tools (measurements, MK_Pauli, MK_VibSpectra, ...).
#
# Python is called as a subprocess, so no Julia/Python binary coupling is
# needed: any Python environment with `qiskit` (and optionally `qiskit-aer`,
# `qiskit-ibm-runtime`) works. Select it with ENV["MOLKET_PYTHON"].
# ==================================================================
# Author: Taha Selim, Nov 2026
# Maintained by: Taha Selim
# ==================================================================

using LinearAlgebra
using JSON3

using ..MK_Pauli: PauliTerm, to_qiskit_label, qwc_groups, measurement_basis,
                  energy_from_counts
using ..MK_VQE: append_measurement_basis!
using ..quantum_gates: q
using ..quantum_circuit: qc_init, op

export QiskitResult, qiskit_python, qiskit_check, qiskit_payload, to_qasm,
       run_qiskit, qiskit_counts, qiskit_statevector, qiskit_estimate,
       qiskit_energy_from_counts, submit_qiskit, retrieve_qiskit,
       to_qiskit_order, from_qiskit_order, qiskit_to_molket_label,
       readout_calibration, mitigate_counts

const RUNNER = normpath(joinpath(@__DIR__, "..", "..", "python", "molket_qiskit_runner.py"))

"""
    QiskitResult

Results returned by Qiskit, in MolKet conventions:

* `counts`      : `Vector{Dict{String,Int}}` (one per circuit), labels as `qc.q_bits`
                  (or listing the measured qubits in the requested order);
* `statevectors`: `Vector{Vector{ComplexF64}}` in the ordering of the circuit;
* `expectation_values`, `std_errors`: one vector per circuit (mode `estimate`);
* `job_id`, `status`, `backend`, `raw` (the whole JSON answer).

Author: Taha Selim, Nov 2026.
"""
Base.@kwdef struct QiskitResult
    backend::String
    mode::String
    shots::Int = 0
    counts::Vector{Dict{String,Int}} = Dict{String,Int}[]
    statevectors::Vector{Vector{ComplexF64}} = Vector{ComplexF64}[]
    expectation_values::Vector{Vector{Float64}} = Vector{Float64}[]
    std_errors::Vector{Vector{Float64}} = Vector{Float64}[]
    job_id::Union{Nothing,String} = nothing
    status::String = "done"
    raw::Any = nothing
end

function Base.show(io::IO, r::QiskitResult)
    print(io, "QiskitResult(backend=", r.backend, ", mode=", r.mode, ", status=", r.status)
    r.job_id === nothing || print(io, ", job_id=", r.job_id)
    isempty(r.counts) || print(io, ", ", length(r.counts), " counts")
    isempty(r.statevectors) || print(io, ", ", length(r.statevectors), " statevectors")
    isempty(r.expectation_values) || print(io, ", ", length(r.expectation_values), " expectation sets")
    print(io, ")")
end

"""
    qiskit_python() -> String

Python executable used for Qiskit: `ENV["MOLKET_PYTHON"]`, else `python3`/`python`.

Author: Taha Selim, Nov 2026.
"""
function qiskit_python()
    # Author: Taha Selim, Nov 2026
    haskey(ENV, "MOLKET_PYTHON") && return ENV["MOLKET_PYTHON"]
    for exe in ("python3", "python")
        Sys.which(exe) === nothing || return exe
    end
    error("No Python found: install Python with `pip install qiskit qiskit-aer` and/or set ENV[\"MOLKET_PYTHON\"]")
end

"""
    qiskit_check() -> Dict

Versions of qiskit, qiskit-aer and qiskit-ibm-runtime seen by the runner
(`nothing` if a package is missing).

Author: Taha Selim, Nov 2026.
"""
function qiskit_check()
    # Author: Taha Selim, Nov 2026
    out = read(`$(qiskit_python()) $RUNNER --check`, String)
    return Dict(String(k) => v for (k, v) in JSON3.read(out))
end

# ----------------------------------------------------------------------------
# ordering helpers
# ----------------------------------------------------------------------------
_bitrev(i::Int, n::Int) = parse(Int, reverse(string(i, base=2, pad=n)), base=2)

"""
    to_qiskit_order(sv, n, big_endian) / from_qiskit_order(sv, n, big_endian)

Reorder a state vector between the MolKet ordering of a circuit and Qiskit's
(little-endian) ordering. Identity for little-endian circuits.

Author: Taha Selim, Nov 2026.
"""
function to_qiskit_order(sv::AbstractVector, n::Int, big_endian::Bool)
    big_endian || return collect(sv)
    out = similar(collect(sv))
    for i in 0:2^n-1
        out[_bitrev(i, n)+1] = sv[i+1]
    end
    return out
end
"Inverse of [`to_qiskit_order`](@ref) (bit reversal is an involution). Taha Selim, Nov 2026."
from_qiskit_order(sv::AbstractVector, n::Int, big_endian::Bool) = to_qiskit_order(sv, n, big_endian)

"""
    qiskit_to_molket_label(key, big_endian; subset=false) -> String

Convert a Qiskit count key (`c_{m-1} ... c_0`) to a MolKet label. For a full
register measurement the result is the label of `qc.q_bits`; for a subset
(`subset=true`) the label lists the measured qubits in the requested order.

Author: Taha Selim, Nov 2026.
"""
function qiskit_to_molket_label(key::AbstractString, big_endian::Bool; subset::Bool=false)
    k = replace(String(key), " " => "")
    return (subset || big_endian) ? reverse(k) : k
end

# ----------------------------------------------------------------------------
# export
# ----------------------------------------------------------------------------
_cplx(z) = [real(z), imag(z)]
_mat(M) = [[_cplx(M[i, j]) for j in 1:size(M, 2)] for i in 1:size(M, 1)]

"""
    qiskit_payload(qc; measure=nothing, name="molket") -> Dict

JSON-ready description of a MolKet circuit for the Qiskit runner. MolKet qubit
`k` is Qiskit qubit `k`; full-register user unitaries and the initial state are
reordered for big-endian circuits.

Author: Taha Selim, Nov 2026.
"""
function qiskit_payload(qc; measure=nothing, name::String="molket")
    # Author: Taha Selim, Nov 2026
    n = qc.n_qubits
    ins = Any[]
    for g in qc.instructions
        qubits = collect(g.qubits)
        if g.name == "unitary" && length(qubits) == n && size(g.matrix, 1) == 2^n && g.ncontrols == 0
            # full-register matrix in MolKet ordering: Qiskit's first qubit is the LSB
            qubits = qc.big_endian ? collect(n-1:-1:0) : collect(0:n-1)
        end
        push!(ins, Dict("name" => g.name, "qubits" => qubits, "ncontrols" => g.ncontrols,
                        "params" => g.params, "matrix" => _mat(g.matrix)))
    end
    init = qc.init_state === nothing ? nothing :
           [_cplx(z) for z in to_qiskit_order(qc.init_state, n, qc.big_endian)]
    meas = measure === nothing ? nothing : (measure == :all || measure == "all" ? "all" : collect(Int, measure))
    return Dict("name" => name, "instructions" => ins, "init_state" => init, "measure" => meas)
end

"""
    to_qasm(qc; measure=true) -> String

OpenQASM 2.0 text of a MolKet circuit (named gates only; user matrices are not
expressible in QASM 2 — use [`run_qiskit`](@ref) for those).

Author: Taha Selim, Nov 2026.
"""
function to_qasm(qc; measure::Bool=true)
    # Author: Taha Selim, Nov 2026
    n = qc.n_qubits
    io = IOBuffer()
    println(io, "OPENQASM 2.0;\ninclude \"qelib1.inc\";")
    println(io, "qreg q[$n];")
    measure && println(io, "creg c[$n];")
    qc.init_state === nothing || error("to_qasm: circuits with a custom initial state are not supported, use run_qiskit")
    base = Dict("id"=>"id", "x"=>"x", "y"=>"y", "z"=>"z", "h"=>"h", "s"=>"s", "sdg"=>"sdg",
                "t"=>"t", "tdg"=>"tdg", "sx"=>"sx")
    for g in qc.instructions
        nc = g.ncontrols
        qs = join(["q[$k]" for k in g.qubits], ",")
        p = g.params
        th = get(p, "theta", get(p, "lambda", 0.0))
        if haskey(base, g.name)
            gn = base[g.name]
            if nc == 0
                println(io, "$gn $qs;")
            elseif nc == 1 && gn in ("x", "y", "z", "h", "sx")
                println(io, "c$gn $qs;")
            elseif nc == 2 && gn == "x"
                println(io, "ccx $qs;")
            else
                error("to_qasm: gate $(g.name) with $nc controls is not in qelib1")
            end
        elseif g.name in ("rx", "ry", "rz") && nc <= 1
            println(io, (nc == 1 ? "c" : ""), g.name, "($th) $qs;")
        elseif g.name == "p" && nc <= 1
            println(io, (nc == 1 ? "cu1" : "u1"), "($(get(p, "lambda", th))) $qs;")
        elseif g.name == "u" && nc <= 1
            args = "$(get(p,"theta",0.0)),$(get(p,"phi",0.0)),$(get(p,"lambda",0.0))"
            println(io, (nc == 1 ? "cu3" : "u3"), "($args) $qs;")
        else
            error("to_qasm: gate $(g.name) ($nc controls) cannot be written in OpenQASM 2")
        end
    end
    measure && for k in 0:n-1
        println(io, "measure q[$k] -> c[$k];")
    end
    return String(take!(io))
end

# ----------------------------------------------------------------------------
# run
# ----------------------------------------------------------------------------
function _call_runner(job::Dict)
    # Author: Taha Selim, Nov 2026
    dir = mktempdir()
    fin = joinpath(dir, "job.json"); fout = joinpath(dir, "result.json")
    open(fin, "w") do io
        JSON3.write(io, job)
    end
    cmd = `$(qiskit_python()) $RUNNER $fin $fout`
    proc = run(pipeline(ignorestatus(cmd); stdout=stdout, stderr=stderr))
    isfile(fout) || error("The Qiskit runner did not produce results (exit code $(proc.exitcode)). Is qiskit installed? Try qiskit_check().")
    res = JSON3.read(read(fout, String))
    rm(dir; recursive=true, force=true)
    if !get(res, :ok, false)
        error("Qiskit runner failed: $(get(res, :error, "?"))\n$(get(res, :traceback, ""))")
    end
    return res
end

function _ibm_dict(ibm_channel, ibm_instance, token_env)
    # Author: Taha Selim, Nov 2026
    d = Dict{String,Any}("token_env" => token_env)
    ibm_channel === nothing || (d["channel"] = ibm_channel)
    ibm_instance === nothing || (d["instance"] = ibm_instance)
    return d
end

function _to_result(res, circuits, measured; big_endian::Bool, n::Int)
    counts = Dict{String,Int}[]
    if haskey(res, :counts)
        for (k, c) in enumerate(res[:counts])
            subset = measured[k] !== nothing && measured[k] != "all"
            push!(counts, Dict(qiskit_to_molket_label(String(key), big_endian; subset=subset) => Int(v)
                               for (key, v) in pairs(c)))
        end
    end
    svs = Vector{ComplexF64}[]
    if haskey(res, :statevectors)
        for sv in res[:statevectors]
            v = ComplexF64[complex(z[1], z[2]) for z in sv]
            push!(svs, from_qiskit_order(v, n, big_endian))
        end
    end
    evs = haskey(res, :expectation_values) ? [Float64.(collect(v)) for v in res[:expectation_values]] : Vector{Float64}[]
    sds = haskey(res, :std_errors) ? [Float64.(collect(v)) for v in res[:std_errors]] : Vector{Float64}[]
    jid = haskey(res, :job_id) ? String(res[:job_id]) : nothing
    return QiskitResult(backend=String(res[:backend]), mode=String(res[:mode]),
                        shots=Int(get(res, :shots, 0)), counts=counts, statevectors=svs,
                        expectation_values=evs, std_errors=sds, job_id=jid,
                        status=String(get(res, :status, "done")), raw=res)
end

"""
    run_qiskit(circuits; mode="counts", backend="aer", shots=4096, measure=:all,
               observables=nothing, optimization_level=1, seed=1234, wait=true,
               resilience_level=nothing, ibm_channel=nothing, ibm_instance=nothing,
               token_env="QISKIT_IBM_TOKEN") -> QiskitResult

Run one MolKet circuit (or a vector of circuits) with Qiskit.

* `mode="counts"`      : sample `shots` measurements (`measure = :all` or a list of qubits);
* `mode="statevector"` : exact state vectors (local);
* `mode="estimate"`    : expectation values of `observables` (a `Vector{PauliTerm}`
  in MolKet labels, or one vector per circuit) with the Qiskit Estimator.

Backends: `"statevector"`, `"aer"`, `"fake:FakeManilaV2"` (noisy simulation with
the noise model of an IBM device), `"ibm:<device>"` / `"ibm:least_busy"` (IBM
Quantum hardware; set `ENV["QISKIT_IBM_TOKEN"]` or save your account with
`QiskitRuntimeService.save_account`). With `wait=false` an IBM job is only
submitted; get it later with [`retrieve_qiskit`](@ref).

All the circuits must have the same number of qubits and convention.

Author: Taha Selim, Nov 2026.
"""
function run_qiskit(circuits; mode::AbstractString="counts", backend::AbstractString="aer",
                    shots::Integer=4096, measure=:all, observables=nothing,
                    optimization_level::Integer=1, seed=1234, wait::Bool=true,
                    precision=nothing, resilience_level=nothing,
                    ibm_channel=nothing, ibm_instance=nothing,
                    token_env::AbstractString="QISKIT_IBM_TOKEN")
    # Author: Taha Selim, Nov 2026
    circs = circuits isa AbstractVector ? circuits : [circuits]
    n = circs[1].n_qubits; be = circs[1].big_endian
    all(c -> c.n_qubits == n && c.big_endian == be, circs) ||
        error("All the circuits must have the same number of qubits and convention")
    meas = mode == "counts" ? (measure == :all ? "all" : collect(Int, measure)) : nothing
    payload = [qiskit_payload(c; measure=meas, name="molket_$k") for (k, c) in enumerate(circs)]
    job = Dict{String,Any}("n_qubits" => n, "circuits" => payload, "backend" => backend,
                           "mode" => mode, "shots" => shots, "seed" => seed,
                           "optimization_level" => optimization_level, "wait" => wait,
                           "ibm" => _ibm_dict(ibm_channel, ibm_instance, token_env))
    precision === nothing || (job["precision"] = precision)
    resilience_level === nothing || (job["resilience_level"] = resilience_level)
    if mode == "estimate"
        observables === nothing && error("mode=\"estimate\" needs observables (Vector{PauliTerm})")
        obs = observables isa AbstractVector{PauliTerm} ? fill(observables, length(circs)) : observables
        job["observables"] = [[[to_qiskit_label(t.label, be), real(t.coeff), imag(t.coeff)] for t in o]
                              for o in obs]
    end
    res = _call_runner(job)
    return _to_result(res, circs, fill(meas, length(circs)); big_endian=be, n=n)
end

"""
    qiskit_counts(qc; shots=4096, backend="aer", measure=:all, kwargs...) -> Dict{String,Int}

Counts of a single circuit, labelled like `qc.q_bits` (or listing `measure`).

Author: Taha Selim, Nov 2026.
"""
qiskit_counts(qc; kwargs...) = run_qiskit(qc; mode="counts", kwargs...).counts[1]

"""
    qiskit_statevector(qc) -> Vector{ComplexF64}

State vector computed by Qiskit, in the ordering of the MolKet circuit (compare
directly with `qc.state_vector`).

Author: Taha Selim, Nov 2026.
"""
qiskit_statevector(qc; kwargs...) = run_qiskit(qc; mode="statevector", backend="statevector", kwargs...).statevectors[1]

"""
    qiskit_estimate(qc, terms; backend="aer", shots=4096, kwargs...) -> (energy, std, per_term)

`<H> = Σ c_P <P>` for the Hamiltonian `terms` (MolKet labels) with the Qiskit
Estimator. `per_term` is empty: the estimator returns the full observable.

Author: Taha Selim, Nov 2026.
"""
function qiskit_estimate(qc, terms::AbstractVector{PauliTerm}; kwargs...)
    # Author: Taha Selim, Nov 2026
    r = run_qiskit(qc; mode="estimate", observables=terms, kwargs...)
    return r.expectation_values[1][1], r.std_errors[1][1], r
end

"""
    qiskit_energy_from_counts(qc, terms; backend="aer", shots=4096, kwargs...) -> (energy, term_values, result)

Energy estimated *in Julia* from raw Qiskit counts: one circuit per qubit-wise
commuting group (measurement-basis rotations appended), counts converted back
to MolKet labels, then `energy_from_counts`. Works on every backend, including
IBM hardware with `wait=false` + [`retrieve_qiskit`](@ref).

Author: Taha Selim, Nov 2026.
"""
function qiskit_energy_from_counts(qc, terms::AbstractVector{PauliTerm}; kwargs...)
    # Author: Taha Selim, Nov 2026
    groups = qwc_groups(terms)
    circs = [append_measurement_basis!(deepcopy(qc), measurement_basis(g)) for g in groups]
    r = run_qiskit(circs; mode="counts", kwargs...)
    E, vals = energy_from_counts(r.counts, groups)
    return E, vals, r
end

"""
    submit_qiskit(circuits; backend="ibm:least_busy", kwargs...) -> QiskitResult

Submit to IBM Quantum without waiting (`status = "submitted"`, `job_id` set).

Author: Taha Selim, Nov 2026.
"""
submit_qiskit(circuits; backend::AbstractString="ibm:least_busy", kwargs...) =
    run_qiskit(circuits; backend=backend, wait=false, kwargs...)

"""
    retrieve_qiskit(job_id, template_circuits; kind="counts", measure=:all, kwargs...) -> QiskitResult

Fetch the results of an IBM Quantum job submitted earlier and convert them to
MolKet conventions (the circuits are needed only for their size/convention).

Author: Taha Selim, Nov 2026.
"""
function retrieve_qiskit(job_id::AbstractString, template_circuits; kind::AbstractString="counts",
                         measure=:all, ibm_channel=nothing, ibm_instance=nothing,
                         token_env::AbstractString="QISKIT_IBM_TOKEN")
    # Author: Taha Selim, Nov 2026
    circs = template_circuits isa AbstractVector ? template_circuits : [template_circuits]
    n = circs[1].n_qubits; be = circs[1].big_endian
    job = Dict{String,Any}("n_qubits" => n, "mode" => "retrieve", "kind" => kind,
                           "backend" => "ibm:", "job_id" => job_id,
                           "ibm" => _ibm_dict(ibm_channel, ibm_instance, token_env))
    res = _call_runner(job)
    meas = measure == :all ? "all" : collect(Int, measure)
    return _to_result(res, circs, fill(meas, length(circs)); big_endian=be, n=n)
end

# ----------------------------------------------------------------------------
# readout-error mitigation (analysis done in Julia)
# ----------------------------------------------------------------------------
"""
    readout_calibration(n; big_endian=true, backend="fake:FakeManilaV2", shots=8192, kwargs...) -> Matrix

Measure the `2^n` computational basis states on `backend` and return the
assignment matrix `A[i, j] = P(read label i | prepared label j)` (labels and
ordering of a MolKet register with the given convention). Meant for small `n`.

Author: Taha Selim, Nov 2026.
"""
function readout_calibration(n::Int; big_endian::Bool=true, backend::AbstractString="fake:FakeManilaV2",
                             shots::Integer=8192, kwargs...)
    # Author: Taha Selim, Nov 2026
    circs = Any[]
    for j in 0:2^n-1
        qc = qc_init(n; big_endian=big_endian, store_matrix=false)
        lab = qc.q_bits[j+1]
        for (k, ch) in enumerate(lab)
            ch == '1' && op(qc, q.X, big_endian ? k - 1 : n - k)
        end
        op(qc, q.II, 0)                      # keeps every circuit non-empty
        push!(circs, qc)
    end
    r = run_qiskit(circs; mode="counts", backend=backend, shots=shots, kwargs...)
    labels = circs[1].q_bits
    A = zeros(2^n, 2^n)
    for j in 1:2^n, (i, lab) in enumerate(labels)
        A[i, j] = get(r.counts[j], lab, 0) / shots
    end
    return A
end

"""
    mitigate_counts(counts, A, labels) -> Dict{String,Float64}

Correct measured counts with the assignment matrix `A` of
[`readout_calibration`](@ref): solves `A p = p_measured`, clips negative
quasi-probabilities and renormalises. `labels` are the register labels
(`qc.q_bits`). The result can be passed to `energy_from_counts`.

Author: Taha Selim, Nov 2026.
"""
function mitigate_counts(counts::AbstractDict, A::AbstractMatrix, labels::AbstractVector)
    # Author: Taha Selim, Nov 2026
    tot = sum(values(counts))
    pm = [get(counts, l, 0) / tot for l in labels]
    p = A \ pm
    p = max.(p, 0.0)
    p ./= sum(p)
    return Dict(l => tot * p[i] for (i, l) in enumerate(labels) if p[i] > 0)
end

end # module
