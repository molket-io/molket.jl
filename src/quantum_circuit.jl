module quantum_circuit
# © MolKet 2023, MIT License.
# This module is part of MolKet.jl package.
## For more information, please visit out website:
# www.molket.io
# This module contains the quantum circuit constructor
# ==================================================================
# Authors: Taha Selim
# Contributor: Alain Chancé
# Updated and maintained by: Taha Selim, Nov 2026
#   Bug fixes (see CHANGELOG.md):
#   - op() used the *global* default convention instead of the convention of
#     the circuit (qc.big_endian); little-endian registers were stored in
#     big-endian order with relabelled states, inconsistent with z_measure.
#   - op(..., user_gate=true) never updated the state vector.
#   - op() could not apply doubly-controlled gates (q2_control was ignored and
#     Op_tensor returned `nothing`).
#   - qU_prep called keyword-only gates (q.P) positionally -> MethodError.
#   - little-endian basis labels are now the Qiskit labels |q_{n-1} ... q_0>,
#     and the state vector uses the Qiskit ordering, so results can be
#     compared one-to-one with Qiskit (see src/qiskit/MK_Qiskit.jl).
#   - every gate is now also recorded in qc.instructions (name, qubits and
#     parameters) so the circuit can be exported to Qiskit/OpenQASM.
#   - the dense circuit matrix qc.qc_matrix is optional (store_matrix keyword),
#     it is 2^n x 2^n and became the memory bottleneck for > 10 qubits.
# ==================================================================

# qiskit order
# https://qiskit.org/documentation/tutorials/circuits/3_summary_of_quantum_operations.html
#https://qiskit.org/documentation/tutorials/circuits/3_summary_of_quantum_operations.html#Basis-vector-ordering-in-Qiskit

#In Qiskit’s convention, higher qubit indices are more significant (little endian convention).
#In many textbooks, controlled gates are presented with the assumption of more significant
#qubits as control, which in our case would be q_1.
# check the qiskit resource for more information
# https://qiskit.org/documentation/stubs/qiskit.circuit.library.CU3Gate.html

using LinearAlgebra
using SparseArrays

# modules loaded once by MolKet.jl
using ..conventions: conventions
using ..quantum_gates: q
using ..QTensor: q_T2D, q_T4D, q_Tctrl
using ..custom_functions: MK_sortrows

# export functions
export qc_init, qc_initialize, init_register, print_initstate, print_statevector,
show_statevector, statevector, op, qc_instructions, gate_label

# Define the default error tolerance for checking the norm of the vector
#const err_tol = 1e-15


# function to print a quantum register and quantum states in latex format
"""
    print_statevector(state_vector, q_states)

Print the basis table `q_states` next to the amplitudes of `state_vector`.

Author: Taha Selim. Updated and maintained by: Taha Selim (Nov 2026) — complex
amplitudes were converted to `Int64` (InexactError).
"""
function print_statevector(
    state_vector::AbstractVector,
    q_states::AbstractMatrix)
    # print a quantum register and quantum states in latex format
    # qc::qc_initstruct: quantum register
    # return: print a quantum register and quantum states in latex format
    # Author: Taha Selim
    # Updated and maintained by: Taha Selim, Nov 2026
    qtab = Any[Int.(q_states) state_vector]
    println("The quantum register and quantum states are: ")
    show(stdout, "text/plain", qtab)
end # end print_latex

# Initizalize the quantum registers of n qubits
"""
    init_register(n; q_order="big-endian")

Legacy helper returning `(register, q_states, n_bas, n_dim, q_order)`.

Author: Taha Selim. Updated and maintained by: Taha Selim (Nov 2026).
"""
function init_register(n::Int64; q_order::String="big-endian")
    # Initialize the quantum register
    # n::Int64: number of qubits
    # q_order::String: order of the qubits in the quantum register
    # return: quantum register of n qubits
    # Author: Taha Selim
    # Updated and maintained by: Taha Selim, Nov 2026

    n_bas = 2 # number of basis states
    n_qubits = n # number of qubits
    n_dim = 2^n # dimensions of the quantum register/Hilbert space
    register = zeros(2^n) # initialize the quantum register
    register[1] = 1.0
    q_tab = [0;1] # initialize the quantum table
    n_count = n_bas
    for i = 2:n_qubits
        q_tab = [zeros(n_count,1) q_tab
                ones(n_count,1) q_tab]
        n_count = n_count*2
    end
    q_states = q_tab

    return register, q_states, n_bas, n_dim, q_order
end # end init_register

Base.@kwdef mutable struct qc_initstruct_old
    # Initialize the quantum register (legacy structure, not used anymore)
    n_qubits::Int64
    q_order::String
    n_bas::Int64
    n_dim::Int64
    state_vector
    q_states
    op_table::Matrix
    qc_matrix
    big_endian::Bool
    show_op_mat::Bool
    show_qc_mat::Bool
end # end qc_initialize


"""
    qc_initstruct

Mutable structure holding a MolKet quantum circuit / register.

| field | meaning |
|-------|---------|
| `n_qubits`, `n_dim = 2^n_qubits` | size of the register |
| `q_order` | `"big-endian"` or `"little-endian"` |
| `state_vector` | current state (Qiskit ordering if little-endian) |
| `q_states`, `q_bits` | basis table (integers) and basis labels (strings) |
| `op_table` | legacy table of applied operations |
| `instructions` | list of applied gates (used by the Qiskit bridge) |
| `qc_matrix` | matrix of the whole circuit (`nothing` if `store_matrix=false`) |

Authors: Taha Selim, Alain Chancé. Updated and maintained by: Taha Selim (Nov 2026).
"""
Base.@kwdef mutable struct qc_initstruct
    # Initialize the quantum register
    n_qubits::Int64
    q_order::String
    n_bas::Int64
    n_dim::Int64
    state_vector
#    state_vector::Array{Float64,1}
    q_states
    # bits of the quantum register, the basis states of the
    # .. Hilbert space
    q_bits
# table of quantum gates and the operations on the quantum register
    op_table::Matrix
# Store the quantum circuit matrix representation
    qc_matrix
# big_endian is used to enforce a default convention
    big_endian::Bool
# show_matrix is used to print the matrix or the quantum gates by default
    show_op_mat::Bool
# show the matrix representation of the quantum circuit
    show_qc_mat::Bool
# list of the applied instructions (added by Taha Selim, Nov 2026)
    instructions::Vector{Any} = Any[]
# keep the dense matrix of the circuit (added by Taha Selim, Nov 2026)
    store_matrix::Bool = true
# initial state vector, needed to export the circuit (added by Taha Selim, Nov 2026)
    init_state = nothing
end # end qc_initialize

"""
    qc_init_old(n; kwargs...)

Deprecated, forwards to [`qc_init`](@ref).

Author: Taha Selim. Updated and maintained by: Taha Selim (Nov 2026).
"""
function qc_init_old(n::Int64; kwargs...)
    # Author: Taha Selim
    # Updated and maintained by: Taha Selim, Nov 2026 (deprecated -> qc_init)
    return qc_init(n; kwargs...)
end

# prepare the gate in case of being parametrized, i.e. rotational gate
# or a phase gate
"""
    qU_prep(Qgate; theta=nothing, phi=nothing, lambda=nothing)

Evaluate a parametrised gate (a `Function` such as `q.Rx`, `q.P`, `q.U`) for the
given angles and return its matrix. Matrices are returned unchanged.

Author: Taha Selim. Updated and maintained by: Taha Selim (Nov 2026) — gates
defined with keyword arguments only (e.g. `q.P`) failed when called positionally.
"""
function qU_prep(Qgate;
    theta=nothing,phi=nothing,lambda =nothing)
# some functions from the quantum_gates.jl file are
# are not or this function is not adapted to.
# We have to check them case by case
# Author: Taha Selim
# Updated and maintained by: Taha Selim, Nov 2026
if !(Qgate isa Function)
    return Qgate
end
kw = Dict{Symbol,Any}()
theta === nothing || (kw[:theta] = theta)
phi === nothing || (kw[:phi] = phi)
lambda === nothing || (kw[:lambda] = lambda)
if isempty(kw)
    error("The gate $(nameof(Qgate)) needs parameters (theta, phi and/or lambda)")
end
# first try the keyword form (U, P, ...), then the positional one (Rx, Ry, Rz, ...)
if hasmethod(Qgate, Tuple{}, Tuple(keys(kw)))
    try
        return Qgate(; kw...)
    catch err
        err isa MethodError || err isa UndefKeywordError || rethrow()
    end
end
if length(kw) == 1
    return Qgate(first(values(kw)))
end
return error("Error in Qgate_rot_prep: cannot evaluate $(nameof(Qgate)) with $(kw)")
end # end Qgate_prep

# function to choose the corresponding tensor library
"""
    Op_tensor(Qgate, qtarget, nqubits; q1control=nothing, q2control=nothing, big_endian=true)

Operator of a 2x2 gate on `qtarget`, optionally controlled by one or two qubits.

Author: Taha Selim. Updated and maintained by: Taha Selim (Nov 2026) — two
control qubits are now supported.
"""
function Op_tensor(Qgate, qtarget::Int64, nqubits::Int64;
    q1control=nothing,q2control=nothing, big_endian::Bool=conventions.big_endian)
# Author: Taha Selim
# Updated and maintained by: Taha Selim, Nov 2026
# get the size of Qgate
n_rows, n_cols = size(Qgate)
# test if the size of the gate is 2x2
if n_rows != 2 || n_cols != 2
error("The size of the gate is not 2x2")
end
controls = Int[c for c in (q1control, q2control) if c !== nothing]
return q_Tctrl(Qgate, qtarget, controls, nqubits; big_endian=big_endian)
end # end Op_tensor

# initialize a table with first row of [action gate/operator control1_qubit,   control2_qubit, target_qubit theta     phi     lambda; gate_object]
function init_op_tab()
    # initialize the first row of the table q_tab
    # Op_ind is the index of the operation in the quantum circuit
    # Op is the name of the operation
    # q1_control is the first control qubit
    # q2_control is the second control qubit
    # q_target is the target qubit
    # theta is the angle of rotation theta
    # phi is the angle of rotation phi
    # lambda is the angle of rotation lambda
    # object is the object of the operation, could be a gate function or a matrix
    # op_mat is the matrix representation of the operation
    # Author: Taha Selim
    # Updated and maintained by: Taha Selim, Nov 2026
    op_tab = Matrix{Any}(undef, 1,10)
    op_tab[1,1:10]=["Op_ind","Op","q1_control","q2_control","q_target",
                "theta","phi","lambda","object","op_mat"]
    return op_tab
end # end init_op_tab

"""
    basis_labels(n, big_endian) -> (q_states::Matrix{Int}, q_bits::Vector{String})

Basis table of an `n`-qubit register. Row `i` corresponds to the amplitude
`state_vector[i]`. Labels are written

* big-endian:    `"q0 q1 ... q_{n-1}"`
* little-endian: `"q_{n-1} ... q1 q0"` (Qiskit labels)

so that in both cases the label is the binary representation of `i-1`.

Author: Taha Selim, Nov 2026.
"""
function basis_labels(n::Int, big_endian::Bool)
    # Author: Taha Selim, Nov 2026
    n_dim = 2^n
    q_bits = [string(i, base=2, pad=n) for i in 0:n_dim-1]
    q_states = [parse(Int, q_bits[i][j]) for i in 1:n_dim, j in 1:n]
    return q_states, q_bits
end

"""
    qc_init(n; big_endian=true, c_sv=nothing, store_matrix=(n<=10), ...) -> qc_initstruct

Create an `n`-qubit register in `|0...0>` (or in the user state `c_sv`).

* `big_endian=true`  : textbook order `|q0 q1 ... q_{n-1}>`
* `big_endian=false` : Qiskit order `|q_{n-1} ... q0>` (state vectors identical to Qiskit's)

Example
```julia
qc = qc_init(2)
op(qc, q.H, 0)
op(qc, q.X, 1, q1_control=0)   # Bell state
show_statevector(qc)
```

Author: Taha Selim. Updated and maintained by: Taha Selim (Nov 2026).
"""
function qc_init(n::Int64;
    big_endian::Bool=conventions.big_endian,
    c_sv= nothing,
#     c_sv::Union{Vector{Float64}, Vector{Int64}, Vector{ComplexF64}} = nothing,
    err_tol::Float64=1e-10,
    show_op_mat::Bool=conventions.show_op_mat,
    show_qc_mat::Bool=conventions.show_qc_mat,
    store_matrix::Bool = n <= 10)
    # Initialize the quantum register
    # n::Int64: number of qubits
    # q_order::String: order of the qubits in the quantum register
    # return: quantum register of n qubits
    # q_order == "big-endian"
    # q_order == "little-endian"
    # Author: Taha Selim
    # Updated and maintained by: Taha Selim, Nov 2026
    n >= 1 || error("The number of qubits must be >= 1")
    # start the function
    n_bas = 2 # number of basis states
    n_qubits = n # number of qubits
    n_dim = 2^n # dimensions of the quantum register/Hilbert space
    state_vector = zeros(ComplexF64, 2^n) # initialize the state_vector
    # create the default statevector of the quantum register:
    state_vector[1] = 1 # set the initial state to |000 ...0>
    # store the order of the qubits, big-endian or little-endian
    # for printing purpose only
    if big_endian
        q_order = "big-endian"
    else
        q_order = "little-endian"
    end

    # construct the table of the quantum states
    q_states, q_bits = basis_labels(n_qubits, big_endian)

    # check if the user has provided a custom statevector
    if c_sv !== nothing
        # check if the custom statevector has the correct dimensions
        if length(c_sv) != n_dim
            error("The custom statevector has the wrong dimensions")
        end
        if isapprox(norm(c_sv), 1, atol=err_tol) == false
            error("The custom statevector is not normalized")
        end
        state_vector = ComplexF64.(collect(c_sv))
    end
    # Initialize the matrix representation of the quantum circuit to
    # the identity matrix of size n_dim
    qc_matrix = store_matrix ? Matrix{ComplexF64}(I, n_dim, n_dim) : nothing

    # initiate the table of quantum gates and operations
    op_table = init_op_tab()
    return qc_initstruct(n_qubits=n_qubits, q_order=q_order, n_bas=n_bas,
                         n_dim=n_dim, state_vector=state_vector,
                         q_states=q_states, q_bits=q_bits, op_table=op_table,
                         qc_matrix=qc_matrix, big_endian=big_endian,
                         show_op_mat=show_op_mat, show_qc_mat=show_qc_mat,
                         instructions=Any[], store_matrix=store_matrix,
                         init_state = c_sv === nothing ? nothing : copy(state_vector))
end # end qc_initialize

# legacy name exported by earlier versions
qc_initialize(n::Int64; kwargs...) = qc_init(n; kwargs...)

# print the initial state of the quantum register
"""
    statevector(qc) -> (q_states, state_vector, q_bits)

Basis table, amplitudes and basis labels of the register, sorted by label.

Author: Taha Selim. Updated and maintained by: Taha Selim (Nov 2026).
"""
function statevector(qc)
    # print the initial state of the quantum register
    # qc::qc_initstruct: quantum register
    # Author: Taha Selim
    # Updated and maintained by: Taha Selim, Nov 2026
    # ... with the labels of basis_labels() the basis is already sorted in
    # ... both conventions (the label of row i is the binary form of i-1).
    q_states = qc.q_states
    state_vector = qc.state_vector
    q_bits = qc.q_bits
    return q_states, state_vector, q_bits
end # end statevector

"""
    show_statevector(qc; digits=6, threshold=0.0)

Print every amplitude with its basis ket. Amplitudes with modulus below
`threshold` are skipped.

Author: Taha Selim. Updated and maintained by: Taha Selim (Nov 2026).
"""
function show_statevector(qc; digits::Int=6, threshold::Real=0.0)
    #print the initial state of the quantum register
    # qc::qc_initstruct: quantum register
    # Author: Taha Selim
    # Updated and maintained by: Taha Selim, Nov 2026
    q_states, state_vector, q_bits = statevector(qc)
    for i in 1:qc.n_dim
        a = state_vector[i]
        abs(a) < threshold && continue
        a = round(real(a), digits=digits) + im*round(imag(a), digits=digits)
        a = imag(a) == 0 ? real(a) : a
        println( a, " * |", q_bits[i], ">")
    end # end for
end # end show_statevector

# legacy versions
show_statevector_old(qc) = show_statevector(qc)
show_statevector_v2(qc) = show_statevector(qc)

# Apply a quantum gate to the quantum register
"""
    op_v1(qc, Qgate)

Apply a full `2^n × 2^n` unitary to the register (legacy; see `op(...; user_gate=true)`).

Author: Taha Selim. Updated and maintained by: Taha Selim (Nov 2026).
"""
function op_v1(qc, Qgate)
    # Apply a quantum gate to the quantum register
    # Author: Taha Selim
    # Updated and maintained by: Taha Selim, Nov 2026
    return op(qc, Qgate, 0; user_gate=true)
end # end apply_gate!

# function to update the table of quantum gates and operations
function qctab_update(qctab, Qgate, qtarget::Int64;
    q1control=nothing,q2control=nothing,
    theta=nothing,phi=nothing,lambda=nothing,
    op_name=nothing,op_mat=nothing,
    big_endian::Bool=conventions.big_endian)
    # Author: Taha Selim
    # Updated and maintained by: Taha Selim, Nov 2026
    # get the size of the rows of the table
    n_rows, n_cols = size(qctab)
    qctab1 = qctab
    op_ind = n_rows
    # table is
    #op_tab[1,1:10]=["Op_ind","Op","q1_control","q2_control","q_target",
    #"theta","phi","lambda","object","op_mat"]
    nn(x) = x === nothing ? "nothing" : x
    qctab2 = Matrix{Any}(undef, 1,10)
    qctab2[1,1:10] = [op_ind, nn(op_name), nn(q1control), nn(q2control), qtarget,
        nn(theta), nn(phi), nn(lambda), Qgate, nn(op_mat)]
        return [qctab1; qctab2]
end # end qctab_update

"""
    gate_label(Qgate) -> String

Name of a MolKet gate (`"h"`, `"x"`, `"rx"`, `"p"`, `"u"`, …, Qiskit naming), or
`"unitary"` for a user supplied matrix.

Author: Taha Selim, Nov 2026.
"""
function gate_label(Qgate)
    # Author: Taha Selim, Nov 2026
    if Qgate isa Function
        fname = string(nameof(Qgate))
        table = Dict("Rx_gate"=>"rx", "Ry_gate"=>"ry", "Rz_gate"=>"rz",
                     "Rz_gate1"=>"rz", "phase_gate"=>"p", "phase_gate_lambda"=>"p",
                     "U_gate"=>"u", "rotation_gate"=>"r")
        return get(table, fname, fname)
    end
    for (name, G) in (("id", q.II), ("x", q.X), ("y", q.Y), ("z", q.Z), ("h", q.H),
                      ("s", q.S), ("sdg", q.S_dag), ("t", q.T), ("tdg", q.T_dag),
                      ("sx", q.SX))
        if size(Qgate) == size(G) && isapprox(Qgate, G; atol=1e-12)
            return name
        end
    end
    return "unitary"
end

# Apply a quantum gate to the quantum register
"""
    op(qc, Qgate, qtarget; q1_control=nothing, q2_control=nothing,
       theta=nothing, phi=nothing, lambda=nothing, user_gate=false) -> qc

Apply a gate to the register **in place** and return it.

* `Qgate` is a 2x2 matrix (`q.H`, `q.X`, any unitary) or a parametrised gate
  (`q.Rx`, `q.Ry`, `q.Rz`, `q.P`, `q.U`) evaluated with `theta/phi/lambda`.
* one or two control qubits turn it into a (doubly-)controlled gate, e.g.
  `op(qc, q.X, 2, q1_control=0, q2_control=1)` is a Toffoli gate.
* `user_gate=true`: `Qgate` is a full `2^n × 2^n` unitary acting on the register
  (`qtarget` is ignored).

Authors: Taha Selim, Alain Chancé (contributor). Updated and maintained by:
Taha Selim (Nov 2026).
"""
function op(qc, Qgate, qtarget::Int64=0;
    q1_control=nothing, q2_control=nothing,
    theta=nothing, phi=nothing, lambda=nothing,
    user_gate::Bool=false,
    err_tol::Float64=1e-10)
    # Apply a quantum gate to the quantum register
    # qc::quantum register
    # gate::Qgate: quantum gate, 2x2 matrix representing a single qubit gate
    # return: quantum register with the quantum gate applied
    # reading the data from the quantum register qc
    # the supplied quantum gate by the user should match the size of the
    # quantum register
    # Author: Taha Selim
    # Updated and maintained by: Taha Selim, Nov 2026
    Nqubits = qc.n_qubits
    Nstates = qc.n_dim
    state_vector = qc.state_vector

    # first record the name of the function
    Qgate_name = gate_label(Qgate)
    params = Dict{String,Float64}()
    if !user_gate
    # Evaluate the gate and prepare the gate for the tensor product
    # First, check if the function is a rotational/phase gate
    # and if so Evaluate it over the theta, phi, and lambda parameters
    # if not, then the function is a single qubit gate
    Qgate = qU_prep(Qgate,theta=theta,phi=phi,lambda=lambda)
    for (pn, pv) in (("theta", theta), ("phi", phi), ("lambda", lambda))
        pv === nothing || (params[pn] = Float64(pv))
    end

    # test the gate
    # First check if the dimensions of the quantum gate are the same
    Qgate_dim = size(Qgate)
    if Qgate_dim[1] != Qgate_dim[2]
        error("The quantum gate is not square")
    end # end if
    # check the unitary condition
    UU = Qgate'*Qgate
    II = Matrix(I, Qgate_dim[1], Qgate_dim[2])
    if isapprox(UU, II,atol=err_tol) == false
        error("The gate is not unitary")
    end

    gate_tensor = Op_tensor(Qgate, qtarget,Nqubits,q1control=q1_control,
                            q2control=q2_control,
                            big_endian=qc.big_endian)
    # and the gate is evaluated directly
    # in the Hilbert space
    qubits = Int[c for c in (q1_control, q2_control) if c !== nothing]
    push!(qubits, qtarget)
    else
    # if the user has provided a custom gate, then the gate is evaluated
    # directly in the Hilbert space
    # test the gate being square
    Qgate_dim = size(Qgate)
    if Qgate_dim[1] != Qgate_dim[2]
        error("The quantum gate is not square")
    end # end if
    # check if the size of the matrix matches the quantum register
    if Qgate_dim[1] != Nstates
        error("The quantum gate and the quantum register do not match")
    end # end if
    # check if the quantum gate is unitary
    UU = Qgate'*Qgate
    II = Matrix(I, Qgate_dim[1], Qgate_dim[2])
    if isapprox(UU, II,atol=err_tol) == false
        error("The gate is not unitary")
    end
    gate_tensor = Qgate
    Qgate_name = "unitary"
    qubits = collect(0:Nqubits-1)
    end

    # Apply the quantum gate to the quantum register
    qc.state_vector = gate_tensor * state_vector

    # update the matrix representation of the quantum circuit
    if qc.store_matrix && qc.qc_matrix !== nothing
        qc.qc_matrix = Matrix(gate_tensor * qc.qc_matrix)
    end

    # record the instruction (used by the Qiskit bridge)
    ncontrols = user_gate ? 0 : count(!isnothing, (q1_control, q2_control))
    push!(qc.instructions, (name = Qgate_name, qubits = qubits,
                            ncontrols = ncontrols, params = params,
                            matrix = Matrix{ComplexF64}(Qgate)))

    # update the op_table (the circuit matrix is stored only for small circuits)
    op_mat = (qc.store_matrix && Nqubits <= 6) ? qc.qc_matrix : nothing
    qctab = qc.op_table
    qc.op_table = qctab_update(qctab, Qgate, user_gate ? -1 : qtarget,
    q1control=q1_control,q2control=q2_control,
    theta=theta,phi=phi,lambda=lambda,
    op_name=Qgate_name,op_mat= op_mat)
    return qc
end # end apply_gate!

"""
    qc_instructions(qc)

Print the list of gates applied to the circuit.

Author: Taha Selim, Nov 2026.
"""
function qc_instructions(qc)
    # Author: Taha Selim, Nov 2026
    for (k, ins) in enumerate(qc.instructions)
        ctrl = ins.ncontrols > 0 ? " controls=$(ins.qubits[1:ins.ncontrols])" : ""
        tgt = ins.qubits[ins.ncontrols+1:end]
        par = isempty(ins.params) ? "" : " " * join(["$k=$(round(v, digits=6))" for (k, v) in sort(collect(ins.params))], " ")
        println(lpad(k, 3), ": ", rpad(ins.name, 8), " target=", tgt, ctrl, par)
    end
end

end # end module
####### end quantum_circuit.jl #######
