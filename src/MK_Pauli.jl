module MK_Pauli
# © MolKet 2026, MIT License — www.molket.io
# Pauli-string algebra: decomposition of qubit Hamiltonians into Pauli strings,
# expectation values from state vectors or from measured counts, grouping of
# qubit-wise commuting terms and the measurement-basis rotations they need.
# ==================================================================
# Author: Taha Selim, Nov 2026
# Maintained by: Taha Selim
# ==================================================================
#
# Label convention
# ----------------
# A Pauli label is a string over {I, X, Y, Z}. Its k-th character acts on the
# k-th tensor factor of the register *in the order of the basis labels*:
#   big-endian    : label = P_{q0} P_{q1} ... P_{q_{n-1}}
#   little-endian : label = P_{q_{n-1}} ... P_{q0}        (Qiskit labels)
# so in both conventions  pauli_matrix(label) = kron(label[1], label[2], ...)
# acts on the state vector of the circuit. Use `to_qiskit_label` to obtain the
# Qiskit label of a big-endian term.

using LinearAlgebra
using SparseArrays

export PauliTerm, pauli_matrix, pauli_decompose, pauli_hamiltonian_matrix,
       pauli_expectation, expectation_value, to_qiskit_label, from_qiskit_label,
       qwc_groups, measurement_basis, expectation_from_counts,
       energy_from_counts, print_pauli_terms

"""
    PauliTerm(label, coeff)

One term `coeff * label` of a qubit operator.

Author: Taha Selim, Nov 2026.
"""
struct PauliTerm
    label::String
    coeff::ComplexF64
end
Base.show(io::IO, t::PauliTerm) = print(io, "PauliTerm(\"", t.label, "\", ", t.coeff, ")")

const _P = Dict('I' => ComplexF64[1 0; 0 1], 'X' => ComplexF64[0 1; 1 0],
                'Y' => ComplexF64[0 -im; im 0], 'Z' => ComplexF64[1 0; 0 -1])

"""
    pauli_matrix(label) -> SparseMatrixCSC

Matrix `label[1] ⊗ label[2] ⊗ ...` of a Pauli string.

Author: Taha Selim, Nov 2026.
"""
function pauli_matrix(label::AbstractString)
    # Author: Taha Selim, Nov 2026
    M = sparse(ComplexF64[1;;])
    for c in uppercase(label)
        M = kron(M, sparse(_P[c]))
    end
    return M
end

"""
    pauli_decompose(H; tol=1e-12) -> Vector{PauliTerm}

Decompose a `2^n × 2^n` matrix as `H = Σ c_P P`, `c_P = tr(P H)/2^n`.
Uses the fact that a Pauli string has one non-zero per row (cost `O(4^n 2^n)`).

Author: Taha Selim, Nov 2026.
"""
function pauli_decompose(H::AbstractMatrix; tol::Real=1e-12)
    # Author: Taha Selim, Nov 2026
    d = size(H, 1)
    size(H, 2) == d || error("The matrix is not square")
    n = round(Int, log2(d))
    2^n == d || error("The dimension $d is not a power of 2: pad the matrix first")
    Hd = Matrix{ComplexF64}(H)
    terms = PauliTerm[]
    chars = ('I', 'X', 'Y', 'Z')
    for code in 0:4^n-1
        # digits: label[1] is the most significant (first tensor factor)
        lab = Vector{Char}(undef, n)
        xmask = 0; c = code
        for k in n:-1:1
            lab[k] = chars[(c & 3) + 1]; c >>= 2
        end
        # P[r, r ⊻ xmask] = phase(r)
        for k in 1:n
            (lab[k] == 'X' || lab[k] == 'Y') && (xmask |= 1 << (n - k))
        end
        acc = zero(ComplexF64)
        for r in 0:d-1
            ph = one(ComplexF64)
            for k in 1:n
                bit = (r >> (n - k)) & 1        # row bit of factor k
                ch = lab[k]
                if ch == 'Z'
                    bit == 1 && (ph = -ph)
                elseif ch == 'Y'
                    # Y = [0 -i; i 0]: <0|Y|1> = -i, <1|Y|0> = i
                    ph *= bit == 0 ? -im : im
                end
            end
            col = r ⊻ xmask
            acc += ph * Hd[col+1, r+1]          # tr(P H) = Σ_r P[r,col] H[col,r]
        end
        cP = acc / d
        abs(cP) > tol && push!(terms, PauliTerm(String(lab), cP))
    end
    return terms
end

"""
    pauli_hamiltonian_matrix(terms) -> Matrix{ComplexF64}

Rebuild the matrix `Σ c_P P` from a list of terms.

Author: Taha Selim, Nov 2026.
"""
function pauli_hamiltonian_matrix(terms::AbstractVector{PauliTerm})
    # Author: Taha Selim, Nov 2026
    n = length(terms[1].label)
    H = spzeros(ComplexF64, 2^n, 2^n)
    for t in terms
        H += t.coeff * pauli_matrix(t.label)
    end
    return Matrix(H)
end

"""
    pauli_expectation(psi, label) -> Float64

`<psi| P |psi>` for a Pauli string `P`.

Author: Taha Selim, Nov 2026.
"""
pauli_expectation(psi::AbstractVector, label::AbstractString) =
    real(dot(psi, pauli_matrix(label) * psi))

"""
    expectation_value(psi, H) -> Float64

`<psi|H|psi>` for a matrix or a list of `PauliTerm`s.

Author: Taha Selim, Nov 2026.
"""
expectation_value(psi::AbstractVector, H::AbstractMatrix) = real(dot(psi, H * psi))
expectation_value(psi::AbstractVector, terms::AbstractVector{PauliTerm}) =
    sum(real(t.coeff) * pauli_expectation(psi, t.label) for t in terms)

"""
    to_qiskit_label(label, big_endian) / from_qiskit_label(label, big_endian)

Convert between MolKet labels (order of the circuit basis labels) and Qiskit
labels (rightmost character = qubit 0). Identity for little-endian circuits.

Author: Taha Selim, Nov 2026.
"""
to_qiskit_label(label::AbstractString, big_endian::Bool) = big_endian ? reverse(label) : String(label)
"Inverse of [`to_qiskit_label`](@ref). Taha Selim, Nov 2026."
from_qiskit_label(label::AbstractString, big_endian::Bool) = big_endian ? reverse(label) : String(label)

"""
    qwc_groups(terms) -> Vector{Vector{PauliTerm}}

Greedy grouping of qubit-wise commuting Pauli terms (each group can be measured
with a single circuit). Identity terms are put in their own group.

Author: Taha Selim, Nov 2026.
"""
function qwc_groups(terms::AbstractVector{PauliTerm})
    # Author: Taha Selim, Nov 2026
    qwc(a, b) = all(x == 'I' || y == 'I' || x == y for (x, y) in zip(a, b))
    groups = Vector{Vector{PauliTerm}}()
    bases = String[]
    for t in sort(terms, by = t -> -count(!=('I'), t.label))
        placed = false
        for (g, base) in enumerate(bases)
            if qwc(base, t.label)
                push!(groups[g], t)
                bases[g] = String([b == 'I' ? c : b for (b, c) in zip(base, t.label)])
                placed = true
                break
            end
        end
        if !placed
            push!(groups, [t]); push!(bases, t.label)
        end
    end
    return groups
end

"""
    measurement_basis(group) -> String

Common measurement basis (string over I,X,Y,Z) of a qubit-wise commuting group.

Author: Taha Selim, Nov 2026.
"""
function measurement_basis(group::AbstractVector{PauliTerm})
    # Author: Taha Selim, Nov 2026
    n = length(group[1].label)
    base = fill('I', n)
    for t in group, (k, c) in enumerate(t.label)
        c != 'I' && (base[k] = c)
    end
    return String(base)
end

"""
    expectation_from_counts(counts, label) -> Float64

Estimate `<P>` from counts measured in the eigenbasis of `P` (i.e. after the
basis rotations of [`measurement_basis`](@ref)). Count labels and `label` must
use the same character order (both MolKet labels, or both Qiskit labels).

Author: Taha Selim, Nov 2026.
"""
function expectation_from_counts(counts::AbstractDict, label::AbstractString)
    # Author: Taha Selim, Nov 2026
    support = [k for (k, c) in enumerate(label) if c != 'I']
    isempty(support) && return 1.0
    tot = 0; acc = 0
    for (bits, c) in counts
        parity = count(k -> bits[k] == '1', support)
        acc += (iseven(parity) ? 1 : -1) * c
        tot += c
    end
    return acc / tot
end

"""
    energy_from_counts(group_counts, groups) -> (energy, term_values)

Energy `Σ c_P <P>` from the counts measured for each qubit-wise commuting group
(`group_counts[g]` are the counts of the circuit of `groups[g]`).

Author: Taha Selim, Nov 2026.
"""
function energy_from_counts(group_counts::AbstractVector, groups::AbstractVector)
    # Author: Taha Selim, Nov 2026
    E = 0.0
    vals = Dict{String,Float64}()
    for (cnt, g) in zip(group_counts, groups), t in g
        v = expectation_from_counts(cnt, t.label)
        vals[t.label] = v
        E += real(t.coeff) * v
    end
    return E, vals
end

"""
    print_pauli_terms(terms; digits=8)

Pretty print a list of Pauli terms.

Author: Taha Selim, Nov 2026.
"""
function print_pauli_terms(terms::AbstractVector{PauliTerm}; digits::Int=8)
    # Author: Taha Selim, Nov 2026
    for t in terms
        c = abs(imag(t.coeff)) < 1e-14 ? round(real(t.coeff), digits=digits) : round(t.coeff, digits=digits)
        println(rpad(t.label, length(t.label) + 2), c)
    end
end

end # module
