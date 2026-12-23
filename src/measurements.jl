module measurements
# © MolKet 2023, MIT License — www.molket.io
# Measurements, sampling (shots) and analysis of the quantum register.
# ==================================================================
# Author: Taha Selim
# Updated and maintained by: Taha Selim, Nov 2026
#   Bug fixes (see CHANGELOG.md):
#   - measure_state assigned the random shots with intervals built in the
#     original order but labelled them with the probability-sorted basis, so
#     counts were attached to the wrong states.
#   - z_measure/x_measure returned NaN state vectors when an outcome had zero
#     probability, and ignored the convention of the circuit by default.
#   - measure_qubits used the big-endian convention for every circuit.
#   - plot_bas4shots skipped/duplicated states when n_dim was not a multiple of 8.
#   - Plots.jl is now an optional dependency (package extension MolKetPlotsExt).
#   New: sample_counts, counts_table, marginal_counts, probabilities.
# ==================================================================

using LinearAlgebra
using Random

using ..conventions: conventions
using ..quantum_circuit: statevector

# export functions
export z_measure, x_measure, peek_states, measure_state, plot_bas4shots,
measure_qubits, find_states, sample_counts, probabilities, marginal_counts,
counts_table, plot_counts, reduced_density_matrix, state_fidelity

"""
    peek_states(qc) -> Matrix

Table `[basis amplitude probability]` of the register, sorted by increasing
probability (the most likely state is the last row).

Author: Taha Selim, Nov 20-21, 2025. Updated and maintained by: Taha Selim (Nov 2026).
"""
function peek_states(qc)
    # Having a peek at the states of a quantum register in the computational basis
    # Inputs
    # ... qc: quantum circuit
    # Outputs
    # ... q_table: table of the quantum register
    # ... q_table[:,1]: basis
    # ... q_table[:,2]: statevector
    # ... q_table[:,3]: probability
    # It computes the probability of each state in the quantum register
    # ... and returns the states sorted by the probability.
    # ==================================================================
    # Author: Taha Selim, Nov 20-21, 2025
    # Updated and maintained by: Taha Selim, Nov 2026
    # ==================================================================
    # get the statevector of the quantum register
    q_states, state_vector, q_bits = statevector(qc)
    # get the proability of each state in the quantum register
    prob = abs.(state_vector).^2
    # get the statevector, the basis, and the prob in a q_table
    q_table = Matrix{Any}(undef,qc.n_dim, 3)
    q_table[:,1] = q_bits # the basis
    q_table[:,2] = state_vector # the statevector
    q_table[:,3] = prob # the probability
    # sort the q_table by the probability
    q_ind = sortperm(prob)
    q_table = q_table[q_ind,:]
    # return the table of the quantum register
    return q_table
end # end peek_states

"""
    probabilities(qc) -> Dict{String,Float64}

Exact probability of every basis label (labels as in `qc.q_bits`).

Author: Taha Selim, Nov 2026.
"""
function probabilities(qc; threshold::Real=0.0)
    # Author: Taha Selim, Nov 2026
    p = abs2.(qc.state_vector)
    return Dict(qc.q_bits[i] => p[i] for i in eachindex(p) if p[i] > threshold)
end

"""
    find_states(qc, qubits) -> Vector{Int}

Integer labels `0:2^k-1` of the states of the `k` measured qubits.

Author: Taha Selim, June 10th, 2025. Updated and maintained by: Taha Selim (Nov 2026).
"""
function find_states(qc, qubits)
    # Inputs:
    # qc: quantum circuit
    # qubits: qubits to measure
    # Outputs:
    # states: states of the qubits in the computational basis
    # get the number of qubits to measure
    # Author: Taha Selim, June 10th, 2025
    # Updated and maintained by: Taha Selim, Nov 2026
    n_qs = length(qubits)
    # get the number of states of the measured qubits
    nstates_q = 2^n_qs
    return collect(0:nstates_q-1)
end # end of the function find_states

# projector |b><b| on `qubit` in the convention of the circuit
function _projector(rho, qubit::Int, nqubits::Int, big_endian::Bool)
    # Author: Taha Selim, Nov 2026 (factorised out of z_measure/x_measure)
    II = Matrix(I, 2, 2)
    P = 1
    order = big_endian ? (0:nqubits-1) : (nqubits-1:-1:0)
    for i in order
        P = kron(P, i == qubit ? rho : II)
    end
    return P
end

_safe_normalize(v) = (nv = norm(v); nv > 0 ? v / nv : v)

"""
    z_measure(qc, qubit; big_endian=qc.big_endian, show=true) -> (qc, sv_0, sv_1, p0, p1)

Projective measurement of `qubit` in the computational (Z) basis. Returns the
two post-measurement states and their probabilities (the register itself is not
collapsed, see [`measure_qubits`](@ref)).

Author: Taha Selim, Nov 15, 2025. Updated and maintained by: Taha Selim (Nov 2026).
"""
function z_measure(qc, qubit::Int; big_endian::Bool=qc.big_endian, show::Bool=true)
  # Measurements in the computational (z-)basis.
  # Depending on the convention, the number of qubits is counted
  # ... from the left or from the right
  # So far, qc is not updated with one of the two possible outcomes
  # ... of the measurement
  # This is done in the sampler.
  # ==================================================================
  # Author: Taha Selim, Nov 15, 2025
  # Updated and maintained by: Taha Selim, Nov 2026
  # check the arxiv notes made by Taha for the math behind the measurements
  # ==================================================================
  nqubits = qc.n_qubits
  sv = qc.state_vector
  ket0 = [1;0]
  ket1 = [0;1]
  # density operator of the |0> state
  rho0 = ket0*ket0'
  # density operator of the |1> state
  rho1 = ket1*ket1'
  P0 = _projector(rho0, qubit, nqubits, big_endian)
  P1 = _projector(rho1, qubit, nqubits, big_endian)
  # New statevectors after the measurements
  sv_0 = P0 * sv
  sv_1 = P1 * sv
  # Calculate the probabilities
  p0 = norm(sv_0)^2
  p1 = norm(sv_1)^2
  # Normalize the new statevectors (a zero vector is returned for p = 0)
  sv_0 = _safe_normalize(sv_0)
  sv_1 = _safe_normalize(sv_1)
  # Print the results
  if show
      println("The probability of measuring the |0> state is $p0")
      println("The probability of measuring the |1> state is $p1")
  end
  # Return the statevectors after the measurements
  return qc,sv_0,sv_1,p0,p1
end # function z_measure

"""
    x_measure(qc, qubit; big_endian=qc.big_endian, show=true) -> (qc, sv_plus, sv_minus, p_plus, p_minus)

Projective measurement of `qubit` in the X basis (`|+>`, `|->`).

Author: Taha Selim, Nov 15, 2025. Updated and maintained by: Taha Selim (Nov 2026).
"""
function x_measure(qc, qubit::Int; big_endian::Bool=qc.big_endian, show::Bool=true)
    # Measurements in the x-basis.
    # ==================================================================
    # Author: Taha Selim, Nov 15, 2025
    # Updated and maintained by: Taha Selim, Nov 2026
    # check the arxiv notes made by Taha for the math behind the measurements
    # ==================================================================
    nqubits = qc.n_qubits
    sv = qc.state_vector
    ket0 = [1;0]
    ket1 = [0;1]
    # density operator of the |+><+| state
    rho_plus = (1/2)*(ket0+ket1)*(ket0'+ket1')
    # density operator of the |-> state
    rho_minus = (1/2)*(ket0-ket1)*(ket0'-ket1')
    P_plus = _projector(rho_plus, qubit, nqubits, big_endian)
    P_minus = _projector(rho_minus, qubit, nqubits, big_endian)
    # New statevectors after the measurements
    sv_plus = P_plus * sv
    sv_minus = P_minus * sv
    # Calculate the probabilities
    p_plus = norm(sv_plus)^2
    p_minus = norm(sv_minus)^2
    # Normalize the new statevectors
    sv_plus = _safe_normalize(sv_plus)
    sv_minus = _safe_normalize(sv_minus)
    # Print the results
    if show
        println("The probability of measuring the |+> state is $p_plus")
        println("The probability of measuring the |-> state is $p_minus")
    end
    # Return the statevectors after the measurements
    return qc,sv_plus,sv_minus,p_plus,p_minus
end # function x_measure

"""
    sample_counts(qc, shots; qubits=nothing, rng=Random.default_rng()) -> Dict{String,Int}

Simulate `shots` measurements of the register in the Z basis. If `qubits` is
given, only those qubits are read and the labels list them in the order given.
With `qubits=nothing` the labels are the register labels `qc.q_bits`.

Author: Taha Selim, Nov 2026.
"""
function sample_counts(qc, shots::Integer; qubits=nothing, rng=Random.default_rng())
    # Author: Taha Selim, Nov 2026
    p = abs2.(qc.state_vector)
    p ./= sum(p)
    cdf = cumsum(p)
    counts = Dict{String,Int}()
    for _ in 1:shots
        k = min(searchsortedfirst(cdf, rand(rng)), length(p))
        label = qc.q_bits[k]
        counts[label] = get(counts, label, 0) + 1
    end
    return qubits === nothing ? counts : marginal_counts(counts, qubits, qc.n_qubits, qc.big_endian)
end

"""
    marginal_counts(counts, qubits, n_qubits, big_endian) -> Dict{String,Int}

Marginalise register counts on the subset `qubits` (labels list the qubits in
the order of `qubits`).

Author: Taha Selim, Nov 2026.
"""
function marginal_counts(counts::AbstractDict, qubits, n_qubits::Integer, big_endian::Bool)
    # Author: Taha Selim, Nov 2026
    pos(qk) = big_endian ? qk + 1 : n_qubits - qk   # character index of qubit qk
    out = Dict{String,Int}()
    for (label, c) in counts
        key = join(label[pos(qk)] for qk in qubits)
        out[key] = get(out, key, 0) + c
    end
    return out
end

"""
    counts_table(counts; rev=true) -> Matrix{Any}

Table `[label count frequency]` sorted by the number of counts.

Author: Taha Selim, Nov 2026.
"""
function counts_table(counts::AbstractDict; rev::Bool=true)
    # Author: Taha Selim, Nov 2026
    labels = collect(keys(counts))
    c = [counts[l] for l in labels]
    perm = sortperm(c, rev=rev)
    tot = sum(c)
    return Any[labels[perm] c[perm] c[perm] ./ tot]
end

"""
    measure_state(qc, shots; plot=true, fig_format="png", save_fig=false, rng=...) -> event_table

Statevector sampler: simulate `shots` measurements of all qubits. Returns the
table `[basis amplitude probability shots]` sorted by the number of shots and,
if Plots.jl is loaded, shows the histogram (see [`plot_bas4shots`](@ref)).

Author: Taha Selim (2023-12-27). Updated and maintained by: Taha Selim (Nov 2026).
"""
function measure_state(qc,shots;fig_format="png",save_fig=false, plot::Bool=true,
                       rng=Random.default_rng())
    ## Execute the simulator
    # Author: Taha Selim
    # Date: 2023-12-27
    # Updated and maintained by: Taha Selim, Nov 2026
    # ... the intervals [start, end) of the cumulative distribution are now built
    # ... in the same order as the labels (they were built in the original
    # ... order and labelled with the probability-sorted basis).
    q_states, state_vector, q_bits = statevector(qc)
    n_dim = qc.n_dim
    # probability density: prob, the square of the absolute value of the statevector
    prob = abs.(state_vector).^2
    # distribute the probabilities over a line interval from 0 to 1
    # The interval from 0 to 1 is divided into n_dim intervals
    # The length of each interval is the probability of the state
    cdf = cumsum(prob) ./ sum(prob)
    # generate a vector of shots random numbers and locate each of them
    state_count = zeros(Int64, n_dim)
    for r in rand(rng, shots)
        k = min(searchsortedfirst(cdf, r), n_dim)
        state_count[k] += 1
    end
    # amend the table with the number of shots per state
    event_table = Matrix{Any}(undef,n_dim, 4)
    event_table[:,1] = q_bits
    event_table[:,2] = state_vector
    event_table[:,3] = prob
    event_table[:,4] = state_count
    # sort the event_table by the number of shots
    event_ind = sortperm(state_count,rev=true)
    event_table = event_table[event_ind,:]
    if plot
        if isempty(methods(plot_bas4shots))
            @info "Load Plots.jl (`using Plots`) to display the histogram of the shots."
        else
            plot_bas4shots(event_table,qc; fig_format=fig_format,save_fig=save_fig)
        end
    end
    return event_table
end # function measure_state

"""
    plot_bas4shots(event_table, qc; fig_format="png", save_fig=true)

Bar chart(s) of the number of shots per basis state (8 states per figure).
Implemented in the Plots.jl extension: run `using Plots` first.

Author: Taha Selim (2023-12-28). Updated and maintained by: Taha Selim (Nov 2026).
"""
function plot_bas4shots end

"""
    plot_counts(counts; title="counts", sort_by=:label)

Bar chart of a counts dictionary (MolKet sampler or Qiskit results).
Implemented in the Plots.jl extension: run `using Plots` first.

Author: Taha Selim, Nov 2026.
"""
function plot_counts end

# partial measurement function
"""
    measure_qubits(qc, qubits; big_endian=qc.big_endian, bas="Zbas", rng=...) -> (qc, outcomes)

Measure (and collapse) the listed qubits one after the other in the Z
(`"Zbas"`) or X (`"Xbas"`) basis. Returns the circuit and the vector of the
obtained outcomes (0/1).

Author: Taha Selim, June 10th, 2025. Updated and maintained by: Taha Selim (Nov 2026).
"""
function measure_qubits(qc, qubits; big_endian::Bool=qc.big_endian, bas= "Zbas",
                        rng=Random.default_rng())
    # Inputs:
    # qc: quantum circuit
    # qubits: qubits to measure
    # big_endian: boolean to determine the endianess of the qubits
    # bas: basis to measure the qubits, default is Z basis
    # Outputs:
    # qc: quantum circuit with measured qubits
    # Author: Taha Selim, June 10th, 2025
    # Updated and maintained by: Taha Selim, Nov 2026
    outcomes = Int[]
    for qk in qubits
        if bas == "Zbas"
            qc,sv_0,sv_1,p0,p1 = z_measure(qc, qk,big_endian=big_endian, show=false)
        elseif bas == "Xbas"
            qc,sv_0,sv_1,p0,p1 = x_measure(qc, qk,big_endian=big_endian, show=false)
        else
            error("Unknown basis $bas, use \"Zbas\" or \"Xbas\"")
        end
        # update the state vector randomly based on the measurement outcomes
        if rand(rng) < p0
            qc.state_vector = sv_0
            push!(outcomes, 0)
        else
            qc.state_vector = sv_1
            push!(outcomes, 1)
        end
    end
    return qc, outcomes
end # end of the function measure_qubits

"""
    reduced_density_matrix(qc, keep) -> Matrix{ComplexF64}

Density matrix of the qubits `keep` (traced over the others). The rows/columns
follow the order of `keep` (first listed qubit = most significant bit).

Author: Taha Selim, Nov 2026.
"""
function reduced_density_matrix(qc, keep)
    # Author: Taha Selim, Nov 2026
    n = qc.n_qubits
    keep = collect(Int, keep)
    rest = [k for k in 0:n-1 if !(k in keep)]
    pos(k) = qc.big_endian ? n - 1 - k : k            # bit position of qubit k
    ψ = qc.state_vector
    dk = 2^length(keep)
    ρ = zeros(ComplexF64, dk, dk)
    idx(a, r) = begin
        i = 0
        for (m, k) in enumerate(keep)
            i |= ((a >> (length(keep) - m)) & 1) << pos(k)
        end
        for (m, k) in enumerate(rest)
            i |= ((r >> (length(rest) - m)) & 1) << pos(k)
        end
        i + 1
    end
    for r in 0:2^length(rest)-1, a in 0:dk-1, b in 0:dk-1
        ρ[a+1, b+1] += ψ[idx(a, r)] * conj(ψ[idx(b, r)])
    end
    return ρ
end

"""
    state_fidelity(ρ, ψ) -> Float64

Fidelity `<ψ|ρ|ψ>` of a density matrix with a pure state (or `|<φ|ψ>|²` for two
state vectors).

Author: Taha Selim, Nov 2026.
"""
state_fidelity(ρ::AbstractMatrix, ψ::AbstractVector) = real(dot(ψ, ρ * ψ))
state_fidelity(φ::AbstractVector, ψ::AbstractVector) = abs2(dot(φ, ψ))

end # module
