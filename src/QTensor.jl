## QTensor is MolKet's tensor library for quantum computing.
## It builds the operators of a quantum register from the minimal (2x2) gates
## through Kronecker (tensor) products.

module QTensor
# Path: src/QTensor.jl
## QTensor is MolKet's tensor library for quantum computing.
# © MIT LICENSE 2023 by MolKet
## wwww.molket.io
# ==================================================================
# Author: Taha Selim
# Tests: Taha Selim and Alain Chancé
# Updated and maintained by: Taha Selim, Nov 2026
#   Bug fixes (see CHANGELOG.md):
#   - q_T2D/q_T4D ignored the qubit convention (the two branches of q_T4D were
#     identical): little-endian registers were stored in big-endian order with
#     relabelled basis states, while z_measure/x_measure assumed the Qiskit
#     ordering -> the wrong qubit was measured. The operators now follow the
#     convention, so little-endian state vectors are identical to Qiskit's.
#   - q_CU_T8D (two control qubits, e.g. Toffoli) was not implemented.
#   - q_tenop used an undefined variable (qubit_index).
#   - the module re-included conventions.jl and quantum_gates.jl, creating
#     several incompatible copies of the same modules.
#   - all constructors now work with sparse matrices (much faster for >8 qubits).
#   New: q_Tctrl, a general multi-controlled gate constructor used by all of the above.
# Check the online notes for the documentation and math details
# ... of the tensor library QTensor.jl behind the code.
# ==================================================================
# References
# Einstein summation convention:
# https://en.wikipedia.org/wiki/Einstein_notation
#
# Ordering of the Kronecker products
# ----------------------------------
#   big-endian    : O = O_0 ⊗ O_1 ⊗ ... ⊗ O_{n-1}   (q0 = most significant bit)
#   little-endian : O = O_{n-1} ⊗ ... ⊗ O_1 ⊗ O_0   (q0 = least significant bit, Qiskit)
# where O_k is the 2x2 operator acting on qubit k.

# import LinearAlgebra and SparseArrays
using LinearAlgebra # https://docs.julialang.org/en/v1/stdlib/LinearAlgebra/
using SparseArrays # https://docs.julialang.org/en/v1/stdlib/SparseArrays/

# conventions are loaded once by MolKet.jl
using ..conventions: conventions

# Export the tensor functions
export tensor_mul, tensor_decomp, tensor_constr

# Export the tensor constructors
export q_tenop, q_T2D, q_T4D, q_CU_T4D, q_CU_T8D, q_Tctrl, kron_chain

# Define the default error tolerance for checking the unitary condition
const err_tol = 1e-10


### General tensor constructor ####
#################################################
# Note: we use the sparse matrices from the Julia package SparseArrays.jl

"""
    tensor_mul(A, B)

Sparse Kronecker product `A ⊗ B`.

Author: Taha Selim. Updated and maintained by: Taha Selim (Nov 2026).
"""
function tensor_mul(A,B)
#function tensor_mul(A::SparseMatrixCSC, B::SparseMatrixCSC)
  # A and B are sparse matrices
  # check if A and B are sparse matrices
  # Author: Taha Selim
  # Updated and maintained by: Taha Selim, Nov 2026
  if !issparse(A)
    A = sparse(A)
  end
  if !issparse(B)
    B = sparse(B)
  end
# Compute the tensor product of A and B
  C = kron(A, B)
  return C # return the tensor product of A and B as a sparse matrix/array
end # tensor_mul

"""
    kron_chain(ops::AbstractVector, big_endian::Bool)

Kronecker product of the list `ops = [O_0, O_1, ..., O_{n-1}]` where `O_k` acts on
qubit `k`. The order of the products follows the qubit convention (see module
header). Returns a sparse matrix.

Author: Taha Selim, Nov 2026.
"""
function kron_chain(ops::AbstractVector, big_endian::Bool)
  # Author: Taha Selim, Nov 2026
  seq = big_endian ? ops : reverse(ops)
  M = sparse(ComplexF64[1;;])
  for O in seq
    M = kron(M, sparse(O))
  end
  return M
end

"""
    q_Tctrl(Ugate, qtarget, qcontrols, nqubits; big_endian=true)

Operator of a (multi-)controlled single-qubit gate `Ugate` acting on `qtarget`
of an `nqubits` register, applied when **all** the qubits in `qcontrols` are in
`|1>`:

    G = I + (|1><1|_{c1} ⊗ ... ⊗ |1><1|_{ck}) ⊗ (U - I)_{target}

`qcontrols` may be empty (plain single-qubit gate). Returns a sparse matrix.

Author: Taha Selim, Nov 2026.
"""
function q_Tctrl(Ugate, qtarget::Integer, qcontrols, nqubits::Integer;
                 big_endian::Bool=conventions.big_endian)
  # Author: Taha Selim, Nov 2026
  qcontrols = collect(Int, qcontrols)
  all(0 .<= vcat(qcontrols, qtarget) .<= nqubits-1) ||
    error("The qubit indices must be integers in range: 0 $(nqubits-1)")
  qtarget in qcontrols && error("The control and target qubits are the same")
  length(unique(qcontrols)) == length(qcontrols) || error("Repeated control qubits")
  size(Ugate) == (2, 2) || error("The size of the gate is not 2x2")
  II = Matrix{ComplexF64}(I, 2, 2)
  rho_1 = ComplexF64[0 0; 0 1] # |1><1|
  if isempty(qcontrols)
    ops = [k == qtarget ? ComplexF64.(Ugate) : II for k in 0:nqubits-1]
    return kron_chain(ops, big_endian)
  end
  ops = Vector{Matrix{ComplexF64}}(undef, nqubits)
  for k in 0:nqubits-1
    if k == qtarget
      ops[k+1] = ComplexF64.(Ugate) - II
    elseif k in qcontrols
      ops[k+1] = rho_1
    else
      ops[k+1] = II
    end
  end
  return sparse(ComplexF64(1)*I, 2^nqubits, 2^nqubits) + kron_chain(ops, big_endian)
end


# Tensor multiplication: construct quantum operator acting on a
# ... a given qubit
"""
    q_tenop(gate, q0_control, q1_control, q_target, nqubits, big_endian=true)

General constructor kept for backward compatibility: builds the operator of
`gate` on `q_target`, controlled by `q0_control` and/or `q1_control` (use a
negative index for "no control").

Author: Taha Selim. Updated and maintained by: Taha Selim (Nov 2026) — the
function referenced an undefined `qubit_index` and returned the bare 2x2 gate.
"""
function q_tenop(gate::Union{Array{Float64}, Array{Int64}, Array{ComplexF64}},
                 q0_control::Int64, q1_control::Int64,
                 q_target::Int64, nqubits::Int64,
                 big_endian::Bool=conventions.big_endian,
                 err_tol::Float64=err_tol)
  # construct the quantum gate acting on the qubit qubit_index
  # ... of a quantum register of nqubits qubits with options for
  # ... big_endian or little_endian convention
  # ... and having one or two control qubits.
  # gate is constructed in the ndimensional qubit (Hilbert) space.
  # check if gate is unitary
  # and if gate is a square matrix
  # Author: Taha Selim
  # Updated and maintained by: Taha Selim, Nov 2026
  # Get the size of the matrix
  r_mat = size(gate)[1]
  c_mat = size(gate)[2]
  if r_mat != c_mat
      error("The gate is not a square matrix")
  end

  # check the unitary condition
  UU = gate'*gate
  II = Matrix(I, r_mat, c_mat)
  if isapprox(UU, II,atol=err_tol) == false
      error("The gate is not unitary")
  end
  controls = [c for c in (q0_control, q1_control) if c >= 0]
  return q_Tctrl(gate, q_target, controls, nqubits; big_endian=big_endian)
end # Qgate_tenop

# Type 1: tensor product of a 2D quantum gate acting on a qubit
"""
    q_T2D_old(gate, qtarget, nqubits)

Legacy implementation kept for reference (big-endian only). Use [`q_T2D`](@ref).

Author: Taha Selim. Updated and maintained by: Taha Selim (Nov 2026).
"""
function q_T2D_old(gate, qtarget::Int64, nqubits::Int64)
  # big_endian::Bool=conventions.big_endian,
  # gate_qn is used to construct the quantum gate acting on the qubit i
  # ... of a quantum register of nqubits qubits
  # Author: Taha Selim
  # Updated and maintained by: Taha Selim, Nov 2026
  # ... the original loop applied kron(II, gate_construct) for the qubits that
  # ... are not the target, i.e. it placed the identities on the wrong side.
  # ... Kept only for backward compatibility; forwards to q_T2D.
  return q_T2D(gate, qtarget, nqubits; big_endian=true)
end # Qgate_T2D



####===========================================####
# Type 1: tensor product of a 2D quantum gate acting on a qubit
#function q_T2D(gate::Union{Array{Float64}, Array{Int64}, Array{ComplexF64}},
"""
    q_T2D(gate, qtarget, nqubits; big_endian=true)

Operator of the single-qubit `gate` (2x2) acting on qubit `qtarget` of an
`nqubits` register, in the requested qubit convention. Sparse result.

Author: Taha Selim. Updated and maintained by: Taha Selim (Nov 2026) — the
convention was ignored before (little-endian circuits were built big-endian).
"""
function q_T2D(gate, qtarget::Int64, nqubits::Int64;
               big_endian::Bool=conventions.big_endian)
  # big_endian::Bool=conventions.big_endian)
  # gate_qn is used to construct the quantum gate acting on the qubit i
  # ... of a quantum register of nqubits qubits
  # gate is a reduced representation of the quantum gate: minimal representation
  # ... of the quantum gate in 2x2 matrices, 4x4 matrices, etc.
  # qubit_target is the index of the qubit on which the gate acts
  # nqubits is the number of qubits in the quantum register
  # big_endian is a boolean variable that indicates whether the qubits are
  # ... ordered in big endian or little endian
  # Return statevector after the action of the operator
  # Author: Taha Selim
  # Updated and maintained by: Taha Selim, Nov 2026
  qubit_end = nqubits-1 # number of qubits in the quantum register
  qubit_initial= 0
  # check if qubit_target is an integer, and in range
  if qtarget <  qubit_initial || qtarget > qubit_end
    error("The target qubit must be an integer in range: ", qubit_initial, " ", qubit_end)
  end
  return q_Tctrl(gate, qtarget, Int[], nqubits; big_endian=big_endian)
end # Qgate_T2D

####===========================================####

# Type 2: tensor product of a 4D quantum gate acting on a target qubit
# ... based on a state of a control qubit.
"""
    q_T4D(Ugate, qtarget, nqubits; qcontrol=0, big_endian=true)

Operator of the controlled gate `C-U` (control `qcontrol`, target `qtarget`)
in an `nqubits` register, built as `|0><0|_c ⊗ I + |1><1|_c ⊗ U`.

Author: Taha Selim. Updated and maintained by: Taha Selim (Nov 2026) — the
big- and little-endian branches were identical.
"""
function q_T4D(Ugate, qtarget::Int64, nqubits::Int64; qcontrol::Int64=0,
  qubit_start_1::Bool=conventions.qubit_start_1,
  big_endian::Bool=conventions.big_endian,
  err_tol::Float64=err_tol)
  # gate is used to construct the quantum gate acting on the qubit_target
  # ... of a quantum register of nqubits qubits provided that the qubit_control
  # ... is in the state |1>.
  # Ugate is a reduced representation of the quantum gate: minimal representation
  # ... of the quantum gate in 2x2 matrices, 4x4 matrices, etc.
  # shorten the word qubit to q in the keywords of the function
  # the function q_T4D contains qcontrol = 0 by default.
  # Author: Taha Selim
  # Updated and maintained by: Taha Selim, Nov 2026
  # strategy: the gate is constructed via two sums
  #   sum 1: |0><0|_control ⊗ I_target ,  sum 2: |1><1|_control ⊗ U_target
  # which is identical to I + |1><1|_control ⊗ (U - I)_target  (see q_Tctrl)
  qubit_start_1 && error("Counting the qubits from 1 is not supported")
  return q_Tctrl(Ugate, qtarget, [qcontrol], nqubits; big_endian=big_endian)
end # tensor_gate_apply

# alias with the name that was exported (but never defined) before
q_CU_T4D(Ugate, qtarget, nqubits; kwargs...) = q_T4D(Ugate, qtarget, nqubits; kwargs...)

# Type 3: tensor product of a 8D quantum gate acting on a target qubit
# ... based on a state of two control qubits.
"""
    q_CU_T8D(Ugate, qubit_control_I, qubit_control_II, qubit_target, nqubits, ...)

Doubly-controlled gate (e.g. Toffoli when `Ugate = q.X`).

Author: Taha Selim. Updated and maintained by: Taha Selim (Nov 2026) — was a
stub printing "not implemented yet".
"""
function q_CU_T8D(Ugate::Union{Array{Float64}, Array{Int64}, Array{ComplexF64}},
    qubit_control_I::Int64, qubit_control_II::Int64, qubit_target::Int64, nqubits::Int64,
    qubit_start_1::Bool=conventions.qubit_start_1,
    big_endian::Bool=conventions.big_endian,
    err_tol::Float64=err_tol)
    # Author: Taha Selim
    # Updated and maintained by: Taha Selim, Nov 2026 (implemented)
    return q_Tctrl(Ugate, qubit_target, [qubit_control_I, qubit_control_II], nqubits;
                   big_endian=big_endian)
end # Qgate_CU_T8D

## Qubit tensor product


### Tensor decomposition: general case ###
# Kroncker decomposition of a tensor

end # module
