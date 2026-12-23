module MK_Hqladder

# Docs
# © MolKet 2024, MIT License
# www.molket.io
# A module defining the expressions of normal coordinates in terms
# of ladder operators

# Author: TSelim April 2024
# Updated and maintained by: Taha Selim, Nov 2026
#   Bug fixes (see CHANGELOG.md):
#   - Qcan_p2: the normal-ordered expansion of Q^2 missed the constant 1/2
#     (Q^2 = (a†a† + 2a†a + 1 + aa)/2).
#   - Qcan_p3: missed the terms 3(a + a†)/2^(3/2) coming from [a, a†] = 1.
#   - Qcan_p4: missed the terms 6a†a† + 12a†a + 6aa + 3 (divided by 4).
#   The powers are now computed exactly: Q^k is evaluated in a basis of N+k
#   states and truncated to N x N, which is identical to the (correct)
#   normal-ordered formula in the infinite basis restricted to N states.
#   New: Qcan_pn(N, k) for any power, Pcan_p2(N), H_harm uses the exact
#   matrix elements.

using LinearAlgebra
using SparseArrays

using ..custom_functions: eye
using ..MK_bosonicOp: a_Op, adag_Op


export Qcan_p1, Qcan_p2, Qcan_p3, Qcan_p4, Qcan_pn, Pcan_p2, H_harm

"""
    Qcan_pn(N, k) -> Matrix{ComplexF64}

Matrix of `Q^k`, `Q = (a + a†)/√2`, in the first `N` harmonic-oscillator states.
The product is evaluated in a basis of `N+k` states and truncated, so all the
matrix elements are exact (no truncation error of the operator products).

Author: Taha Selim, Nov 2026.
"""
function Qcan_pn(N::Int, k::Int)
    # Author: Taha Selim, Nov 2026
    k >= 0 || error("The power must be >= 0")
    M = N + k
    Q = (a_Op(M) + adag_Op(M)) / sqrt(2)
    return (Q^k)[1:N, 1:N]
end

"""
    Qcan_p1(N)

Dimensionless normal coordinate `Q = (a + a†)/√2` in a basis of `N` HO states.

Author: TSelim (April 30th 2024). Updated and maintained by: Taha Selim (Nov 2026).
"""
function Qcan_p1(N)
    # Normal coordinates (canonical/dimensionless) in terms of ladder operators
    # Inputs
    # N : number of qubits, or the number of modes
    # Outputs
    # Q : normal coordinate
    # Reference:
    # https://en.wikipedia.org/wiki/Quantum_harmonic_oscillator
    # Also, check the latex notes for more details.
    # This reference is a good source for the quantum harmonic oscillator
    # and the bosonic operators: https://arxiv.org/abs/1805.09928
    # TSelim April 30th 2024
    # Updated and maintained by: Taha Selim, Nov 2026

    # Normal coordinate Q = (a + adag) / sqrt(2)
    # Construct a and adag operators
    a = a_Op(N)
    adag = adag_Op(N)
    Q = (a + adag) / sqrt(2)
    return Q
end # function Qcan_p1

"""
    Qcan_p2(N)

`Q^2 = (a†a† + 2a†a + 1 + aa)/2` in a basis of `N` HO states (exact elements).

Author: TSelim (May 2nd 2024). Updated and maintained by: Taha Selim (Nov 2026).
"""
function Qcan_p2(N)
    # Normal coordinates (canonical/dimensionless) in terms of ladder operators
    # TSelim April May 2nd 2024
    # Updated and maintained by: Taha Selim, Nov 2026
    # Normal coordinate Q^2 = 0.5*(a_dag*a_dag + 2*a_dag*a + 1 + a*a)
    # ... the identity (from a*a_dag = a_dag*a + 1) was missing.
    return Qcan_pn(N, 2)
end # function Qcan_p2

# Qcan_p3 is Qcan ^ 3
"""
    Qcan_p3(N)

`Q^3 = (a†³ + 3a†²a + 3a†a² + a³ + 3a† + 3a)/2^{3/2}` in `N` HO states (exact elements).

Author: TSelim (May 6 2024). Updated and maintained by: Taha Selim (Nov 2026).
"""
function Qcan_p3(N)
    # Normal coordinates (canonical/dimensionless) in terms of ladder operators
    # TSelim April May 6 2024
    # Updated and maintained by: Taha Selim, Nov 2026
    # ... the terms 3(a_dag + a)/2^(3/2) were missing in the normal ordering.
    return Qcan_pn(N, 3)
end # function Qcan_p3

# Qcan_p4 is Qcan ^ 4
"""
    Qcan_p4(N)

`Q^4 = (a†⁴ + 4a†³a + 6a†²a² + 4a†a³ + a⁴ + 6a†² + 12a†a + 6a² + 3)/4` in `N`
HO states (exact elements).

Author: TSelim (May 6 2024). Updated and maintained by: Taha Selim (Nov 2026).
"""
function Qcan_p4(N)
    # Normal coordinates (canonical/dimensionless) in terms of ladder operators
    # TSelim April May 6 2024
    # Updated and maintained by: Taha Selim, Nov 2026
    # ... the terms (6a_dag^2 + 12a_dag*a + 6a^2 + 3)/4 were missing.
    return Qcan_pn(N, 4)
end # function Qcan_p4

"""
    Pcan_p2(N)

`P^2 = -(a† - a)^2/2` in a basis of `N` HO states (exact elements).

Author: Taha Selim, Nov 2026.
"""
function Pcan_p2(N::Int)
    # Author: Taha Selim, Nov 2026
    M = N + 2
    P = im * (adag_Op(M) - a_Op(M)) / sqrt(2)
    return (P^2)[1:N, 1:N]
end

# Harmonic oscillator ladder operators
"""
    H_harm(N; omega=1)

Harmonic-oscillator Hamiltonian `ω (a†a + 1/2)` in `N` HO states.

Author: TSelim (May 9th 2024). Updated and maintained by: Taha Selim (Nov 2026).
"""
function H_harm(N;omega=1)
    # Harmonic oscillator ladder operators
    # Inputs
    # N : number of qubits, or the number of modes
    # Outputs
    # Hamiltonian : Harmonic oscillator Hamiltonian matrix in the harmonic oscillator basis
    # TSelim, May 9th 2024
    # Updated and maintained by: Taha Selim, Nov 2026

    # Construct a and adag operators
    a = a_Op(N)
    adag = adag_Op(N)
    # Construct the Hamiltonian matrix
    Hamiltonian = omega *(adag*a + 0.5*eye(N))
    return Hamiltonian

end # function H_harm


end  # module MK_Hqladder
