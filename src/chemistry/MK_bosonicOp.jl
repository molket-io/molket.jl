module MK_bosonicOp

# Docs
# © MolKet 2024, MIT License
# www.molket.io
# A module defining the bosonic operators
# used in the quantum molecular dynamics simulations
# and the quantum algorithms

# Author: TSelim April 2024
# Updated and maintained by: Taha Selim, Nov 2026
#   - added the momentum and position (dimensionless) operators p_Op, q_Op.

using LinearAlgebra

#export a, adag, n, commutator
export a_Op, adag_Op, n_Op, commutator, a_quOp, adag_quOp, q_Op, p_Op

"""
    a_Op(N)

Annihilation operator `a` in a basis of `N` harmonic-oscillator states (`a|n> = sqrt(n)|n-1>`).

Author: TSelim (April 2024). Updated and maintained by: Taha Selim (Nov 2026).
"""
function a_Op(Nq::Int)
    # Updated and maintained by: Taha Selim, Nov 2026
    # Create annihilation operator
    # Inputs
    # Nq : number of qubits, or the number of modes
    # ...  check the latex notes for more details.
    # Outputs
    # a : annihilation operator
    # Reference:
    # https://en.wikipedia.org/wiki/Quantum_harmonic_oscillator
    # Also, check the latex notes for more details.
    # This reference is a good source for the quantum harmonic oscillator 
    # and the bosonic operators: https://arxiv.org/abs/1805.09928 
    # TSelim April 4th 2024
    # TSelim April 30th 2024: I changed the size of the matrix to Nq instead of 2^Nq
    # ... to make it consistent with the number of qubits/modes.
    # Preparing the matrix for the annihilation operator that matches that size of the Hilbert space
    # ... of the qubits/modes is done in function a_quOp
    dim = Nq
    a = zeros(Complex{Float64},dim,dim)
    for i in 1:dim-1
        a[i,i+1] = sqrt(i)
    end
    return a
end # function aOp

"""
    adag_Op(N)

Creation operator `a†` in a basis of `N` harmonic-oscillator states.

Author: TSelim (April 2024). Updated and maintained by: Taha Selim (Nov 2026).
"""
function adag_Op(Nq::Int)
    # Updated and maintained by: Taha Selim, Nov 2026
    # Create creator operator
    # Inputs
    # Nq : number of qubits, or the number of modes
    # ...  check the latex notes for more details.
    # Outputs
    # a_dag : creator operator
    # Reference:
    # https://en.wikipedia.org/wiki/Quantum_harmonic_oscillator
    # Also, check the latex notes for more details.
    # This reference is a good source for the quantum harmonic oscillator
    # and the bosonic operators: https://arxiv.org/abs/1805.09928
    # TSelim April 4th 2024
    # TSelim April 30th 2024: I changed the size of the matrix to Nq instead of 2^Nq
    # ... to make it consistent with the number of qubits/modes.
    # Preparing the matrix for the creation operator that matches that size of the Hilbert space 
    # ... of the qubits/modes is done in function adag_quOp
    dim = Nq
    a_dag = zeros(Complex{Float64},dim,dim)
    for i in 1:dim-1
        a_dag[i+1,i] = sqrt(i)
    end
    return a_dag
end # function adag_Op

"""
    n_Op(N)

Number operator `a†a` in a basis of `N` harmonic-oscillator states.

Author: TSelim (April 2024). Updated and maintained by: Taha Selim (Nov 2026).
"""
function n_Op(Nq::Int)
    # Updated and maintained by: Taha Selim, Nov 2026
    # Create number operator
    # Inputs
    # Nq : number of qubits, or the number of modes
    # ...  check the latex notes for more details.
    # Outputs
    # n : number operator
    # Reference:
    # https://en.wikipedia.org/wiki/Quantum_harmonic_oscillator
    # Also, check the latex notes for more details.
    # This reference is a good source for the quantum harmonic oscillator
    # and the bosonic operators: https://arxiv.org/abs/1805.09928
    # TSelim April 4th 2024
    dim = Nq
    n = zeros(Complex{Float64},dim,dim)
    for i in 1:dim
        n[i,i] = i-1
    end
    return n
end # function n_Op

"""
    commutator(A, B)

Commutator `AB - BA`.

Author: TSelim (April 30th 2024). Updated and maintained by: Taha Selim (Nov 2026).
"""
function commutator(A,B)
    # Updated and maintained by: Taha Selim, Nov 2026
#    # Commutator of two operators
     # Inputs
        # A : operator A
        # B : operator B
        # Outputs
        # C : commutator of A and B
        # Reference:

        # TSelim April 30th 2024
        C = A*B - B*A
        return C
end # function commutator

# Make the bosonic operators qubit Hilbert space operators
"""
    a_quOp(Nq)

Annihilation operator in the `2^Nq` states that `Nq` qubits can encode (binary encoding).

Author: TSelim (April 30th 2024). Updated and maintained by: Taha Selim (Nov 2026).
"""
function a_quOp(Nq::Int)
    # Updated and maintained by: Taha Selim, Nov 2026
    # Create annihilation operator
    # Inputs
    # Nq : number of qubits, or the number of modes
    # ...  check the latex notes for more details.
    # Outputs
    # a : annihilation operator
    # Reference:
    # https://en.wikipedia.org/wiki/Quantum_harmonic_oscillator
    # Also, check the latex notes for more details.
    # This reference is a good source for the quantum harmonic oscillator 
    # and the bosonic operators: https://arxiv.org/abs/1805.09928 
    # TSelim April 30th 2024
    dim = 2^Nq
    a = a_Op(dim)
    return a
end # function a_Op

# Make the bosonic operators qubit Hilbert space operators
"""
    adag_quOp(Nq)

Creation operator in the `2^Nq` states that `Nq` qubits can encode (binary encoding).

Author: TSelim (April 30th 2024). Updated and maintained by: Taha Selim (Nov 2026).
"""
function adag_quOp(Nq::Int)
    # Create creator operator
    # Inputs
    # Nq : number of qubits, or the number of modes
    # ...  check the latex notes for more details.
    # Outputs
    # a_dag : creator operator
    # Reference:
    # https://en.wikipedia.org/wiki/Quantum_harmonic_oscillator
    # Also, check the latex notes for more details.
    # This reference is a good source for the quantum harmonic oscillator
    # and the bosonic operators: https://arxiv.org/abs/1805.09928
    # TSelim April 30th 2024
    dim = 2^Nq
    a_dag = adag_Op(dim)
    return a_dag
end # function adag_Op


"""
    q_Op(N) -> Matrix{ComplexF64}

Dimensionless position operator `q = (a + a†)/√2` in a basis of `N` HO states.

Author: Taha Selim, Nov 2026.
"""
function q_Op(N::Int)
    # Author: Taha Selim, Nov 2026
    return (a_Op(N) + adag_Op(N)) / sqrt(2)
end

"""
    p_Op(N) -> Matrix{ComplexF64}

Dimensionless momentum operator `p = i(a† - a)/√2` in a basis of `N` HO states.

Author: Taha Selim, Nov 2026.
"""
function p_Op(N::Int)
    # Author: Taha Selim, Nov 2026
    return im * (adag_Op(N) - a_Op(N)) / sqrt(2)
end

end # module