module conventions
# A module defining the conventions of the quantum circuit
# ... and the quantum gates
# ... and the classical registers
# ... and the quantum registers
# ... and the quantum states
# ... and the quantum operators
# ... and the quantum circuits
# ... and the quantum algorithms

# © MolKet 2023, MIT License
# www.molket.io
# ==================================================================
# Authors: Taha Selim and Alain Chancé
# Updated and maintained by: Taha Selim, Nov 2026
#   - module is now included exactly once by src/MolKet.jl (no duplicated
#     copies of the conventions in every sub-module).
#   - added `qubit_start_1`, `show_matrix` that were referenced but undefined.
# ==================================================================

# Define the convention of the sequence of the qubits and the classical registers
# ... in the quantum circuit
# choose between "big-endian" or "little-endian"
#
#  big-endian    : |q0 q1 ... q_{n-1}>   (q0 is the most significant bit, textbook order)
#  little-endian : |q_{n-1} ... q1 q0>   (q0 is the least significant bit, Qiskit order)
big_endian::Bool = true
little_endian::Bool = false
qubit_begin::Bool = false
qubit_start_1::Bool = false # qubits are counted from 0 (false) or from 1 (true); only 0 is supported
show_op_mat::Bool = false   # show the matrix of the operators
show_qc_mat::Bool = false   # show the matrix of the quantum circuit
show_matrix::Bool = false   # legacy alias used by older notebooks

# Julia Machine epsilon
# https://docs.julialang.org/en/v1/manual/integers-and-floating-point-numbers/#Machine-epsilon
err_tol = 100.0*eps(Float64) #err_tol=2.22044e-14

# Tolerance used to test the unitarity of the gates (gates built from
# ... floating point numbers like 1/sqrt(2) are unitary to ~1e-15 only)
unitary_tol::Float64 = 1e-10

# Seed for the Random module
# https://docs.julialang.org/en/v1/stdlib/Random/
# Random.seed! (seed)
seed = 1234

# Define the level of the printed information
verbose::Int64 = 0 # 0: no print, 1: print, 2: print and plot
verbose0::Bool = verbose == 0
verbose1::Bool = verbose == 1
verbose2::Bool = verbose == 2


export big_endian, verbose, verbose0, verbose1, verbose2, little_endian,
show_matrix, err_tol, unitary_tol, seed, show_qc_mat, show_op_mat, qubit_start_1

end # module conventions
