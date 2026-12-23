module MK_VQE
# © MolKet 2026, MIT License — www.molket.io
# Variational quantum algorithms on MolKet circuits:
#   - hardware-efficient Ry/CX ansatz (real amplitudes, Qiskit's RealAmplitudes),
#   - VQE for the ground state and VQD (variational quantum deflation) for the
#     excited states,
#   - shot-based energy estimation with qubit-wise commuting groups, exactly as
#     it is done on a quantum computer (and in MK_Qiskit).
# A dependency-free Nelder–Mead optimiser is included.
# ==================================================================
# Author: Taha Selim, Nov 2026
# Maintained by: Taha Selim
# Updated by: Taha Selim, Dec 2026
#   - fast real state vector of the ansatz (`ry_cx_state`), parameter-shift
#     gradients, `optimizer=:lbfgs` in `vqe`/`vqd` (needed beyond ~10 parameters,
#     where Nelder–Mead stalls), warm starts (`initial_thetas`);
#   - compute–uncompute overlap circuit and `vqd_custom`, the VQD loop with
#     user-supplied energy/overlap functions (shots, Qiskit, IBM hardware).
# Builds on: vqe_test1.ipynb (Taha Selim, Alain Chancé)
# ==================================================================

using LinearAlgebra
using Random

using ..quantum_gates: q
using ..quantum_circuit: qc_init, op
using ..measurements: sample_counts
using ..MK_Pauli: PauliTerm, pauli_matrix, expectation_value, qwc_groups,
                  measurement_basis, energy_from_counts
using ..MK_Optimize: lbfgs, spsa

export ry_cx_ansatz, n_params_ry_cx, nelder_mead, vqe, vqd,
       append_measurement_basis!, measurement_circuits, estimate_energy_shots,
       ry_cx_state, parameter_shift_gradient, ry_cx_overlap_circuit,
       overlap_from_counts, vqd_custom

"""
    n_params_ry_cx(nq, reps) = nq*(reps+1)

Number of parameters of [`ry_cx_ansatz`](@ref).

Author: Taha Selim, Nov 2026.
"""
n_params_ry_cx(nq::Int, reps::Int) = nq*(reps+1)

"""
    ry_cx_ansatz(nq, theta; reps=1, big_endian=true, entanglement=:linear) -> qc

Hardware-efficient real-amplitude ansatz: `reps` blocks of
`[Ry(θ) on every qubit] -> CX ladder`, followed by a final Ry layer
(equivalent to Qiskit's `RealAmplitudes(nq, reps, entanglement="linear")`).
Real amplitudes are enough for real symmetric Hamiltonians such as the
vibrational Hamiltonians of MK_VibSpectra.

Author: Taha Selim, Nov 2026.
"""
function ry_cx_ansatz(nq::Int, theta::AbstractVector; reps::Int=1, big_endian::Bool=true,
                      entanglement::Symbol=:linear, init_state=nothing)
    # Author: Taha Selim, Nov 2026
    length(theta) == n_params_ry_cx(nq, reps) ||
        error("ry_cx_ansatz needs $(n_params_ry_cx(nq, reps)) parameters, got $(length(theta))")
    qc = qc_init(nq; big_endian=big_endian, c_sv=init_state, store_matrix=false)
    k = 1
    for r in 0:reps
        for j in 0:nq-1
            op(qc, q.Ry, j, theta=theta[k]); k += 1
        end
        r == reps && break
        pairs = entanglement == :full ? [(a, b) for a in 0:nq-2 for b in a+1:nq-1] :
                                       [(a, a+1) for a in 0:nq-2]
        for (a, b) in pairs
            op(qc, q.X, b, q1_control=a)
        end
    end
    return qc
end

"""
    ry_cx_state(nq, theta; reps=1, big_endian=true, entanglement=:linear) -> Vector{Float64}

State vector of [`ry_cx_ansatz`](@ref) computed directly on the amplitudes
(no circuit object, no operator matrices): identical to
`ry_cx_ansatz(...).state_vector` but much faster, for the inner loop of VQE/VQD.
The state is real.

Author: Taha Selim, Dec 2026.
"""
function ry_cx_state(nq::Int, theta::AbstractVector; reps::Int=1, big_endian::Bool=true,
                     entanglement::Symbol=:linear)
    # Author: Taha Selim, Dec 2026
    length(theta) == n_params_ry_cx(nq, reps) ||
        error("ry_cx_state needs $(n_params_ry_cx(nq, reps)) parameters, got $(length(theta))")
    d = 1 << nq
    psi = zeros(d); psi[1] = 1.0
    pos(k) = big_endian ? nq - 1 - k : k        # bit of qubit k in the basis index
    pairs = entanglement == :full ? [(a, b) for a in 0:nq-2 for b in a+1:nq-1] :
                                   [(a, a+1) for a in 0:nq-2]
    k = 1
    for r in 0:reps
        for j in 0:nq-1
            c, s = cos(theta[k]/2), sin(theta[k]/2); k += 1
            m = 1 << pos(j)
            @inbounds for i in 0:d-1
                if i & m == 0
                    a0, a1 = psi[i+1], psi[i+m+1]
                    psi[i+1]   = c*a0 - s*a1
                    psi[i+m+1] = s*a0 + c*a1
                end
            end
        end
        r == reps && break
        for (a, b) in pairs                      # CX: control a, target b
            ma, mb = 1 << pos(a), 1 << pos(b)
            @inbounds for i in 0:d-1
                if i & ma != 0 && i & mb == 0
                    psi[i+1], psi[i+mb+1] = psi[i+mb+1], psi[i+1]
                end
            end
        end
    end
    return psi
end

"""
    parameter_shift_gradient(cost, theta) -> Vector

Exact gradient of a cost function built from expectation values of circuits in
which every parameter is the angle of one rotation gate (as in `ry_cx_ansatz`):
`∂C/∂θ_i = [C(θ + π/2 e_i) − C(θ − π/2 e_i)] / 2`. It needs only cost
evaluations, so it can also be measured on a quantum computer.

Author: Taha Selim, Dec 2026.
"""
function parameter_shift_gradient(cost, theta::AbstractVector)
    # Author: Taha Selim, Dec 2026
    g = zeros(length(theta))
    x = float.(collect(theta))
    for i in eachindex(x)
        x0 = x[i]
        x[i] = x0 + pi/2; cp = cost(x)
        x[i] = x0 - pi/2; cm = cost(x)
        x[i] = x0
        g[i] = (cp - cm) / 2
    end
    return g
end

"""
    ry_cx_overlap_circuit(nq, theta, theta_ref; reps=1, big_endian=true, entanglement=:linear) -> qc

Compute–uncompute circuit `U(theta_ref)† U(theta) |0…0>`: the probability of
measuring `0…0` is the overlap `|<ψ(theta_ref)|ψ(theta)>|²` needed by VQD on a
quantum computer (see [`overlap_from_counts`](@ref)).

Author: Taha Selim, Dec 2026.
"""
function ry_cx_overlap_circuit(nq::Int, theta::AbstractVector, theta_ref::AbstractVector;
                               reps::Int=1, big_endian::Bool=true, entanglement::Symbol=:linear)
    # Author: Taha Selim, Dec 2026
    qc = ry_cx_ansatz(nq, theta; reps=reps, big_endian=big_endian, entanglement=entanglement)
    pairs = entanglement == :full ? [(a, b) for a in 0:nq-2 for b in a+1:nq-1] :
                                   [(a, a+1) for a in 0:nq-2]
    for r in reps:-1:0
        for j in nq-1:-1:0
            op(qc, q.Ry, j, theta=-theta_ref[r*nq + j + 1])
        end
        r == 0 && break
        for (a, b) in reverse(pairs)
            op(qc, q.X, b, q1_control=a)
        end
    end
    return qc
end

"""
    overlap_from_counts(counts) -> Float64

Fraction of the all-zero outcome in the counts of an overlap circuit.

Author: Taha Selim, Dec 2026.
"""
function overlap_from_counts(counts::AbstractDict)
    # Author: Taha Selim, Dec 2026
    tot = sum(values(counts)); z = 0
    for (bits, c) in counts
        all(==('0'), bits) && (z += c)
    end
    return z / tot
end

"""
    nelder_mead(f, x0; step=0.5, maxiter=5000, ftol=1e-10, xtol=1e-8) -> (xmin, fmin, iterations)

Minimal Nelder–Mead simplex minimiser (no external dependency).

Author: Taha Selim, Nov 2026.
"""
function nelder_mead(f, x0::AbstractVector; step::Real=0.5, maxiter::Int=5000,
                     ftol::Real=1e-10, xtol::Real=1e-8)
    # Author: Taha Selim, Nov 2026
    n = length(x0)
    S = [float.(collect(x0)) for _ in 1:n+1]
    for i in 1:n
        S[i+1][i] += step
    end
    F = [f(s) for s in S]
    it = 0
    while it < maxiter
        it += 1
        p = sortperm(F); S = S[p]; F = F[p]
        (abs(F[end] - F[1]) < ftol && maximum(norm(s - S[1]) for s in S) < xtol) && break
        c = sum(S[1:n]) / n
        xr = c + (c - S[end]); fr = f(xr)
        if fr < F[1]
            xe = c + 2*(c - S[end]); fe = f(xe)
            if fe < fr
                S[end], F[end] = xe, fe
            else
                S[end], F[end] = xr, fr
            end
        elseif fr < F[n]
            S[end], F[end] = xr, fr
        else
            xc = fr < F[end] ? c + 0.5*(xr - c) : c + 0.5*(S[end] - c)
            fc = f(xc)
            if fc < min(fr, F[end])
                S[end], F[end] = xc, fc
            else
                for i in 2:n+1
                    S[i] = S[1] + 0.5*(S[i] - S[1]); F[i] = f(S[i])
                end
            end
        end
    end
    k = argmin(F)
    return S[k], F[k], it
end

function _restarted_min(cost, np; restarts, rng, maxiter)
    best = (fill(0.0, np), Inf)
    for r in 1:restarts
        x0 = r == 1 ? fill(0.1, np) : 2pi .* rand(rng, np)
        x, fx, _ = nelder_mead(cost, x0; maxiter=maxiter)
        x, fx, _ = nelder_mead(cost, x; step=0.1, maxiter=maxiter)   # polish
        fx < best[2] && (best = (x, fx))
    end
    return best
end

function _lbfgs_min(cost, np; restarts, rng, maxiter, x0=nothing)
    # random restarts of L-BFGS with parameter-shift gradients; keeps the history
    best = (zeros(np), Inf, Float64[])
    grad(θ) = parameter_shift_gradient(cost, θ)
    for r in 1:(x0 === nothing ? restarts : 1)
        start = x0 === nothing ? 2pi .* rand(rng, np) .- pi : float.(collect(x0))
        hist = Float64[]
        x, fx, _ = lbfgs(cost, grad, start; maxiter=maxiter, callback=f -> push!(hist, f))
        fx < best[2] && (best = (x, fx, hist))
    end
    return best
end

"""
    vqe(H, nq; reps=2, restarts=4, big_endian=true, seed=1234) -> NamedTuple

Variational quantum eigensolver (state-vector simulation with MolKet) for the
Hamiltonian `H` (matrix or `Vector{PauliTerm}`, in the convention of the
register). Returns `energy`, optimal `theta`, the circuit `qc` and the state.
`optimizer = :nelder_mead` (default) or `:lbfgs` (parameter-shift gradients;
for real symmetric `H`, recommended beyond ~10 parameters).

Author: Taha Selim, Nov 2026. Updated: Taha Selim, Dec 2026 (`optimizer`).
"""
function vqe(H, nq::Int; reps::Int=2, restarts::Int=4, big_endian::Bool=true,
             seed::Int=1234, maxiter::Int=20000, optimizer::Symbol=:nelder_mead,
             initial_theta=nothing)
    # Author: Taha Selim, Nov 2026
    Hm = H isa AbstractVector{PauliTerm} ? sum(real(t.coeff)*pauli_matrix(t.label) for t in H) : H
    np = n_params_ry_cx(nq, reps)
    if optimizer == :lbfgs
        Hr = real.(Matrix(Hm))
        costr(θ) = (ψ = ry_cx_state(nq, θ; reps=reps, big_endian=big_endian); dot(ψ, Hr, ψ))
        θ, E, hist = _lbfgs_min(costr, np; restarts=restarts, rng=MersenneTwister(seed),
                                maxiter=min(maxiter, 1000), x0=initial_theta)
        qc = ry_cx_ansatz(nq, θ; reps=reps, big_endian=big_endian)
        return (energy = E, theta = θ, qc = qc, state = qc.state_vector, history = hist)
    end
    cost(θ) = expectation_value(ry_cx_ansatz(nq, θ; reps=reps, big_endian=big_endian).state_vector, Hm)
    θ, E = _restarted_min(cost, np; restarts=restarts, rng=MersenneTwister(seed), maxiter=maxiter)
    qc = ry_cx_ansatz(nq, θ; reps=reps, big_endian=big_endian)
    return (energy = E, theta = θ, qc = qc, state = qc.state_vector)
end

"""
    vqd(H, nq, nstates; reps=2, beta=nothing, restarts=4, big_endian=true, seed=1234) -> NamedTuple

Variational quantum deflation: the `k`-th state minimises
`<ψ(θ)|H|ψ(θ)> + β Σ_{j<k} |<ψ_j|ψ(θ)>|²`. `beta` defaults to twice the spectral
range of `H`. Returns vectors `energies`, `thetas`, `circuits`, `states`
(sorted by energy).

`optimizer = :nelder_mead` (default) or `:lbfgs` (parameter-shift gradients,
random restarts; for real symmetric `H`). With `:lbfgs` the result also has
`histories` (cost per iteration of each state) and `initial_thetas` warm-starts
each state.

Author: Taha Selim, Nov 2026. Updated: Taha Selim, Dec 2026 (`optimizer`).
"""
function vqd(H, nq::Int, nstates::Int; reps::Int=2, beta=nothing, restarts::Int=4,
             big_endian::Bool=true, seed::Int=1234, maxiter::Int=20000,
             optimizer::Symbol=:nelder_mead, initial_thetas=nothing)
    # Author: Taha Selim, Nov 2026
    Hm = H isa AbstractVector{PauliTerm} ? Matrix(sum(real(t.coeff)*pauli_matrix(t.label) for t in H)) : Matrix(H)
    ev = eigvals(Hermitian((Hm + Hm')/2))
    β = beta === nothing ? 2*(ev[end] - ev[1]) : beta
    np = n_params_ry_cx(nq, reps)
    rng = MersenneTwister(seed)
    states = Vector{Vector{ComplexF64}}(); thetas = Vector{Vector{Float64}}(); energies = Float64[]
    if optimizer == :lbfgs
        Hr = real.(Hm)
        rstates = Vector{Vector{Float64}}(); histories = Vector{Vector{Float64}}()
        for k in 1:nstates
            function costr(θ)
                ψ = ry_cx_state(nq, θ; reps=reps, big_endian=big_endian)
                c = dot(ψ, Hr, ψ)
                for φ in rstates
                    c += β * dot(φ, ψ)^2
                end
                return c
            end
            θ, _, hist = _lbfgs_min(costr, np; restarts=restarts, rng=rng, maxiter=min(maxiter, 1000),
                                    x0 = initial_thetas === nothing ? nothing : initial_thetas[k])
            ψ = ry_cx_state(nq, θ; reps=reps, big_endian=big_endian)
            push!(rstates, ψ); push!(thetas, θ); push!(energies, dot(ψ, Hr, ψ)); push!(histories, hist)
        end
        p = sortperm(energies)
        circuits = [ry_cx_ansatz(nq, thetas[i]; reps=reps, big_endian=big_endian) for i in p]
        return (energies = energies[p], thetas = thetas[p], circuits = circuits,
                states = [ComplexF64.(rstates[i]) for i in p], histories = histories[p])
    end
    for k in 1:nstates
        function cost(θ)
            ψ = ry_cx_ansatz(nq, θ; reps=reps, big_endian=big_endian).state_vector
            c = expectation_value(ψ, Hm)
            for φ in states
                c += β * abs2(dot(φ, ψ))
            end
            return c
        end
        θ, _ = _restarted_min(cost, np; restarts=restarts, rng=rng, maxiter=maxiter)
        ψ = ry_cx_ansatz(nq, θ; reps=reps, big_endian=big_endian).state_vector
        push!(states, ψ); push!(thetas, θ); push!(energies, expectation_value(ψ, Hm))
    end
    p = sortperm(energies)
    circuits = [ry_cx_ansatz(nq, thetas[i]; reps=reps, big_endian=big_endian) for i in p]
    return (energies = energies[p], thetas = thetas[p], circuits = circuits, states = states[p])
end

"""
    vqd_custom(energy, overlap, nparams, nstates; beta, optimizer=:spsa, maxiter=150,
               initial_thetas=nothing, warm=initial_thetas !== nothing, seed=1234,
               verbose=false) -> NamedTuple

VQD loop with user-supplied functions, for cost functions that are *measured*
(MolKet sampler, Qiskit simulators with noise, IBM hardware):

* `energy(θ)`          -> estimate of `<ψ(θ)|H|ψ(θ)>`;
* `overlap(θ, θ_ref)`  -> estimate of `|<ψ(θ_ref)|ψ(θ)>|²` (e.g. from
  [`ry_cx_overlap_circuit`](@ref) and [`overlap_from_counts`](@ref)).

`optimizer = :spsa` (noise tolerant) or `:nelder_mead`. With `initial_thetas`
(e.g. from an ideal simulation) each state is refined from that start with
small steps. Returns `energies`, `thetas`, `histories` in the order found.

Author: Taha Selim, Dec 2026.
"""
function vqd_custom(energy, overlap, nparams::Int, nstates::Int; beta::Real,
                    optimizer::Symbol=:spsa, maxiter::Int=150, initial_thetas=nothing,
                    warm::Bool=initial_thetas !== nothing, seed::Int=1234, verbose::Bool=false)
    # Author: Taha Selim, Dec 2026
    rng = MersenneTwister(seed)
    thetas = Vector{Vector{Float64}}(); energies = Float64[]; histories = Vector{Vector{Float64}}()
    for k in 1:nstates
        refs = copy(thetas)
        hist = Float64[]
        function cost(θ)
            c = energy(θ)
            for θr in refs
                c += beta * overlap(θ, θr)
            end
            push!(hist, c)
            return c
        end
        x0 = initial_thetas === nothing ? 2pi .* rand(rng, nparams) .- pi : float.(collect(initial_thetas[k]))
        if optimizer == :spsa
            θ, _ = warm ? spsa(cost, x0; maxiter=maxiter, step=0.02, c=0.05, rng=rng) :
                          spsa(cost, x0; maxiter=maxiter, rng=rng)
        elseif optimizer == :nelder_mead
            θ, _, _ = nelder_mead(cost, x0; step=warm ? 0.05 : 0.5, maxiter=maxiter, ftol=1e-6, xtol=1e-4)
        else
            error("vqd_custom: optimizer must be :spsa or :nelder_mead")
        end
        E = energy(θ)
        push!(thetas, θ); push!(energies, E); push!(histories, hist)
        verbose && println("  state $(k-1): E = $(round(E, digits=4))   ($(length(hist)) cost evaluations, $optimizer)")
    end
    return (energies = energies, thetas = thetas, histories = histories)
end

"""
    append_measurement_basis!(qc, basis) -> qc

Append the single-qubit rotations that map the eigenbasis of the Pauli string
`basis` (MolKet label order) onto the computational basis:
`X -> H`, `Y -> S† then H`, `Z, I -> nothing`.

Author: Taha Selim, Nov 2026.
"""
function append_measurement_basis!(qc, basis::AbstractString)
    # Author: Taha Selim, Nov 2026
    n = qc.n_qubits
    for (k, c) in enumerate(basis)
        qk = qc.big_endian ? k - 1 : n - k
        if c == 'X'
            op(qc, q.H, qk)
        elseif c == 'Y'
            op(qc, q.S_dag, qk); op(qc, q.H, qk)
        end
    end
    return qc
end

"""
    measurement_circuits(qc, terms) -> (circuits, groups)

One copy of `qc` per qubit-wise commuting group of `terms`, with the
measurement-basis rotations appended. Run them on any backend (MolKet sampler
or Qiskit) and pass the counts to `energy_from_counts(counts, groups)`.

Author: Taha Selim, Nov 2026.
"""
function measurement_circuits(qc, terms::AbstractVector{PauliTerm})
    # Author: Taha Selim, Nov 2026
    groups = qwc_groups(terms)
    circs = [append_measurement_basis!(deepcopy(qc), measurement_basis(g)) for g in groups]
    return circs, groups
end

"""
    estimate_energy_shots(qc, terms, shots; rng=...) -> (energy, term_values)

Estimate `<H>` with `shots` simulated measurements per group (MolKet sampler),
i.e. with the same statistics as on a (noise-free) quantum computer.

Author: Taha Selim, Nov 2026.
"""
function estimate_energy_shots(qc, terms::AbstractVector{PauliTerm}, shots::Int;
                               rng=Random.default_rng())
    # Author: Taha Selim, Nov 2026
    circs, groups = measurement_circuits(qc, terms)
    counts = [sample_counts(c, shots; rng=rng) for c in circs]
    return energy_from_counts(counts, groups)
end

end # module
