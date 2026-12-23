module quantum_gates
#module Qgate_create
########## Module quantum_gates ##########
# © MolKet 2023, MIT License.

# This module is part of MolKet.jl package.
## For more information, please visit out website: 
# www.molket.io 
# ----------------------------------------------------

## Documentations
# This module contains the constructor of the quantum gates.
# The quantum gates are constructed using the Julia's matrix structure.
# The quantum gates are stored in a structure called qgate.
# The structure qgate is exported from this module.
# The structure qgate contains the following gates:
# 1- Identity gate
# 2- Hadamard gate
# 3- Pauli-X gate
# 4- Pauli-Y gate
# 5- Pauli-Z gate
# 6- Phase gate
# 7- Pi/8 gate
# 8- Controlled Not gate
# 9- Controlled Y gate
# 10- Controlled Z gate
# 11- Controlled Controlled Not gate
# 12- Controlled Controlled Y gate
# 13- Controlled Controlled Z gate
# 14- Swap gate
# 15- Controlled Swap gate
# 16- U3 gate
# 17- Controlled U3 gate
# 18- Custom gate

# The structure qgate is exported from this module.
# The structure qgate is used in the quantum_circuit.jl module.

## This module is part of MolKet.jl package
# © Taha Selim and Alain Chancé 2023
# ==================================================================
# Authors: Taha Selim and Alain Chancé
# Updated and maintained by: Taha Selim, Nov 2026
#   Bug fixes (see CHANGELOG.md):
#   - CH_gate referenced undefined q_control/q_target -> now arguments.
#   - CRz_gate (big-endian) had exp(+i*lambda/2) on both |1x> states.
#   - Rz_gate returned the phase gate P(theta); it now returns the standard
#     Rz(theta) = diag(exp(-i theta/2), exp(i theta/2)) (Qiskit definition).
#     The phase gate is still available as q.P.
#   - CU_gate now follows the Qiskit CU3 definition (target block U(theta,phi,lambda)).
#   - q.P accepts the angle both as keyword (lambda=...) and positional argument.
#   - unitary checks use an absolute tolerance (1e-16 relative rejected H, ...).
#   - XX/YY/ZZ are symmetric in the two qubits -> valid in both conventions.
#   - C_U_gate (little-endian) had U_10 in the wrong column (non-unitary).
#   - new gate: q.SX (sqrt(X), native IBM gate).
# ==================================================================


using LinearAlgebra

# conventions module is loaded once by MolKet.jl
using ..conventions: conventions

## only export the basic gates structure 
export qgate, q, Rz_gate1

# Define the default error tolerance for checking the unitary condition
const err_tol = 1e-10


## Define the functions to construct the quantum gates ###
###################################################################################
# Controlled gates constructor 
function ctrl_gate(gate;big_endian::Bool=conventions.big_endian)
# Controlled gate constructor  
# works only with big-endian
# Authors: Taha Selim and Alain Chancé
# Updated and maintained by: Taha Selim, Nov 2026
# gate::Union{Array{Float64}, Array{Int64}, Array{ComplexF64}}: basic gate
# big_endian::Bool: convention of the qubits, by default is true
# check if big_endian is true or else print error 
    if !big_endian
        error("The little-endian convention is not valid for ctrl_gate function")
    end
        r_mat = size(gate)[1]
        c_mat = size(gate)[2]
        # First check the gate is 2x2 or square matrix 
        if r_mat != c_mat
            error("The gate is not a square matrix")
        end
        # Construct Controlled gate
        # Define Identity matrix
        II = Matrix(I, r_mat, c_mat)
        M0 = zeros(r_mat, c_mat)
        return [II M0; M0 gate]
    end

# Create a function to construct a custom gate provided by the user
function user_gate(
    gate::Union{Array{Float64}, Array{Int64}, Array{ComplexF64}}; 
           err_tol::Float64=err_tol)
    # Custom gate constructor: custom_gate(gate)
    # gate is supplied by the user
    # it is assumed to be the basic gate of the minimum dimension
    # gate::Union{Array{Float64}, Array{Int64}, Array{ComplexF64}}: custom gate
    # rtol::Float64: relative tolerance for checking the unitary condition
    # return: custom gate
    # First check the gate is 2x2 or square matrix
    r_mat = size(gate)[1]
    c_mat = size(gate)[2]
    if r_mat != c_mat
        error("The gate is not a square matrix")
    end
    # check the unitary condition
    # Updated and maintained by: Taha Selim, Nov 2026 (absolute tolerance)
    UU = gate'*gate
    II = Matrix(I, r_mat, c_mat)
    if isapprox(UU, II,atol=err_tol) == false
        error("The gate is not unitary")
    end
    return gate
end # end custom_gate gate

function U_gate(;theta=0.0, phi=0.0, lambda=0.0)
    # Updated and maintained by: Taha Selim, Nov 2026
#function U_gate(theta::Float64, phi::Float64, lambda::Float64)
    # U_general_gate(theta, phi, lambda)
    # theta::Float64: angle of rotation around the x-axis
    # phi::Float64: angle of rotation around the y-axis
    # lambda::Float64: angle of rotation around the z-axis
    # return: U_general gate
    # Define the U_general gate
    U = [cos(theta/2) -exp(1im*lambda)*sin(theta/2); 
         exp(1im*phi)*sin(theta/2) exp(1im*(phi+lambda))*cos(theta/2)]
    return U
end # end U_general_gate

function phase_gate(;lambda)
    # phase_gate(lambda), a special case of the U-gate 
    # Authors: Taha Selim and Alain Chancé
    # Updated and maintained by: Taha Selim, Nov 2026 (positional method added below)
    # U_gate is general phase gate; a function of three Euler angles
    # lambda::Float64: angle of rotation around the z-axis
    # return: phase gate
    # Formal definition of the phase gate
    # P(lambda) = u(0,0,lambda)
    # Define the phase gate
    P = U_gate(lambda=lambda)
    return P
end # end phase_gate
# positional form, so that op(qc, q.P, 0, lambda=pi/4) and q.P(pi/4) both work
# Updated and maintained by: Taha Selim, Nov 2026
phase_gate(lambda::Real) = phase_gate(lambda=lambda)


function phase_gate_lambda(lambda)
    # Updated and maintained by: Taha Selim, Nov 2026
    # phase_gate(lambda)
    # this implementation is similar to function phase_gate(lambda)
    # lambda::Float64: angle of rotation around the z-axis
    # return: phase gate
    # Formal definition of the phase gate
    # P(lambda) = u(0,0,lambda)
    # Define the phase gate
    P = [ 1 0;
          0 exp(1im*lambda)
        ]
    return P
end # end phase_gate2

function rotation_gate(theta::Real;pauli_gate::String)
    # rotation_gate(theta, pauli_axis)
    # theta::Float64: angle of rotation around the pauli_axis
    # pauli_axis::String: pauli axis of rotation
    # return: rotation gate
    # Define the rotation gate
    if pauli_gate == "x"
        Rx = U_gate(theta=theta,phi=-pi/2,lambda=pi/2)
#        Rx = U_gate(theta,-pi/2,pi/2)
        return Rx
    elseif pauli_gate == "y"
        Ry = U_gate(theta=theta)
#        Ry = U_gate(theta,0.0,0.0)
        return Ry
    elseif pauli_gate == "z"
        # Updated and maintained by: Taha Selim, Nov 2026: standard Rz
        Rz = Rz_gate(theta)
#        Rz = U_gate(0.0,0.0,theta)
        return Rz
    else
        error("The pauli axis is not defined")
    end
end # end rotation_gate

function Rx_gate(theta)
    # Updated and maintained by: Taha Selim, Nov 2026
    # Rx_gate(theta)
    # theta::Float64: angle of rotation around the x-axis
    # return: Rx gate
    # Define the Rx gate
    Rx = U_gate(theta=theta,phi=-pi/2,lambda=pi/2)
#    Rx = U_gate(theta=theta,-pi/2,pi/2)
    return Rx
end # end Rx_gate

function Ry_gate(theta)
    # Updated and maintained by: Taha Selim, Nov 2026
    # Ry_gate(theta)
    # theta::Float64: angle of rotation around the y-axis
    # return: Ry gate
    # Define the Ry gate
    Ry = U_gate(theta=theta)
#    Ry = U_gate(theta=theta,0.0,0.0)
    return Ry
end # end Ry_gate

function Rz_gate(theta)
    # Rz_gate(theta)
    # theta::Float64: angle of rotation around the z-axis
    # return: Rz gate
    # Define the Rz gate
    # Updated and maintained by: Taha Selim, Nov 2026
    # ... before: Rz = U_gate(lambda=theta), which is the phase gate P(theta)
    # ... = exp(i theta/2) Rz(theta). The global phase matters as soon as the
    # ... gate is controlled, so the standard (Qiskit) definition is used now.
    Rz = [exp(-im*theta/2) 0;
          0                exp(im*theta/2)]
    return Rz
end # end Rz_gate

"""
    Rz_gate1(phi)

`diag(exp(-iφ/2), exp(iφ/2))` (arXiv:2209.08187); identical to `q.Rz(φ)`.

Author: Taha Selim and Alain Chancé. Updated and maintained by: Taha Selim (Nov 2026).
"""
function Rz_gate1(phi)
    # Updated and maintained by: Taha Selim, Nov 2026
    # Rphi_gate(phi)
    # phi::Float64: angle of rotation around the z-axis
    # return: Rphi gate
    # a custom gate definition based on the matrix represrenation of 
    # ... the rotation around the z-axis mentioned in the following paper 
    # arXiv:2209.08187v1 [quant-ph] 16 Sep 2022
    Rz = [
        exp(-im*phi/2) 0;
        0              exp(im*phi/2)
    ]
    return Rz
end # end Rphi_gate

function C_U_gate(q_control::Int64,q_target::Int64; 
    theta::Real, phi::Real, lambda::Real, gamma::Real=0.0,
    big_endian::Bool=conventions.big_endian)
    # C_U_gate()
    # two-qubit gate applied on the second qubit if the first qubit is in
    # the state |1>
    # Inputs
    # q_control::Int64: control qubit
    # q_target::Int64: target qubit
    # theta::Float64: angle of rotation around the x-axis
    # phi::Float64: angle of rotation around the y-axis
    # lambda::Float64: angle of rotation around the z-axis
    # gamma::Float64: angle of rotation around the control qubit
    # big_endian::Bool: convention of the qubits, by default is true
    # return: C_U gate

    # evaluate the Unitary gate U 
    # References: 
    # https://qiskit.org/documentation/stable/0.26/tutorials/circuits/3_summary_of_quantum_operations.html
    # https://qiskit.org/documentation/stubs/qiskit.circuit.library.CUGate.html
    # Define the C_U gate
    if q_control == q_target
        error("The control and target qubits are the same")
    elseif (big_endian && q_control < q_target) || (!big_endian && q_control > q_target)
   # Test for big-endian convention and the control qubit is the LSB 
        # |LSB .... MSB> = |q_control q_target>
        # OR 
        # Test for little-endian convention and the control qubit is the MSB
        # |MSB .... LSB> = |q_control q_target>
        # Define the C_U gate
        C_U = [1 0 0 0; 
        0 1 0 0; 
        0 0 exp(im*gamma)*cos(theta/2) -exp(im*(gamma+lambda))*sin(theta/2);
        0 0 exp(im*(gamma+phi))*sin(theta/2) exp(im*(gamma+phi+lambda))*cos(theta/2)]
        return C_U
    else
        # Updated and maintained by: Taha Selim, Nov 2026: the U_10 element was
        # ... placed in column 3 instead of column 2 (non-unitary matrix).
        C_U = [1 0 0 0; 
        0 exp(im*gamma)*cos(theta/2) 0 -exp(im*(gamma+lambda))*sin(theta/2);
        0 0 1 0; 
        0 exp(im*(gamma+phi))*sin(theta/2) 0 exp(im*(gamma+phi+lambda))*cos(theta/2)]
        return C_U
    end # end if statement for the control and target qubits

end # end C_U_gate


function CX_gate(q_control::Int64,q_target::Int64, 
    big_endian::Bool=conventions.big_endian)
    # Updated and maintained by: Taha Selim, Nov 2026
    # CX_gate()
    # two-qubit gate applied on the second qubit if the first qubit is in
    # the state |1>
    # Inputs
    # q_control::Int64: control qubit
    # q_target::Int64: target qubit
    # big_endian::Bool: convention of the qubits, by default is true
    # return: CX gate
    # check whether the control and target qubits are different
    if q_control == q_target
        error("The control and target qubits are the same")
    elseif (big_endian && q_control < q_target) || (!big_endian && q_control > q_target)
        # Test for big-endian convention and the control qubit is the LSB 
        # |LSB .... MSB> = |q_control q_target>
        # OR 
        # Test for little-endian convention and the control qubit is the MSB
        # |MSB .... LSB> = |q_control q_target>
        # Define the CX gate
        CX =  ctrl_gate([0 1;
                         1 0])
        return CX
    else
        # Case: little-endian convention and the control qubit is the LSB
        # This is qiskit convention. 
        # |MSB .... LSB> = |q_control q_target>
        # Define the CX gate
        CX = [1 0 0 0;
              0 0 0 1;
              0 0 1 0;
              0 1 0 0]
        return CX
    end # end if statement for the control and target qubits
    end # end CX_gate

function CY_gate(q_control::Int64,q_target::Int64, 
    big_endian::Bool=conventions.big_endian)
    # Updated and maintained by: Taha Selim, Nov 2026
    # CY_gate()
    # two-qubit gate applied on the second qubit if the first qubit is in
    # the state |1>
    # Inputs
    # q_control::Int64: control qubit
    # q_target::Int64: target qubit
    # big_endian::Bool: convention of the qubits, by default is true
    # return: CY gate
    # check whether the control and target qubits are different
    if q_control == q_target
        error("The control and target qubits are the same")
    elseif (big_endian && q_control < q_target) || (!big_endian && q_control > q_target)
        # Test for big-endian convention and the control qubit is the LSB 
        # |LSB .... MSB> = |q_control q_target>
        # OR 
        # Test for little-endian convention and the control qubit is the MSB
        # |MSB .... LSB> = |q_control q_target>
        # Define the CY gate
        CY =  ctrl_gate([0 -1im;
                         1im 0])
        return CY
    else
        # Case: little-endian convention and the control qubit is the LSB
        # This is qiskit convention. 
        # |MSB .... LSB> = |q_control q_target>
        # Define the CY gate
        CY = [1 0 0   0;
              0 0 0 -1im;
              0 0 1   0;
              0 1im 0 0]
        return CY
    end # end if statement for the control and target qubits
    end # end CY_gate


function CZ_gate()
    # Updated and maintained by: Taha Selim, Nov 2026
    # CZ_gate()
    # two-qubit gate applied on the second qubit if the first qubit is in 
    # the state |1>
    # Inputs 
    # return: CZ gate
    # Important note: the CZ gate is symmetric and it is the same in both 
    # ... conventions and it is the same regardless of the control qubit 
    # ... position, being the LSB or the MSB.
    CZ = ctrl_gate([1 0; 
                     0 -1])
    return CZ
end # end CZ_gate


function CH_gate(q_control::Int64=0, q_target::Int64=1,
    big_endian::Bool=conventions.big_endian)
    # C_H(): controlled Hadamard gate
    # Updated and maintained by: Taha Selim, Nov 2026
    # ... q_control and q_target were used but not defined (UndefVarError).
    # two-qubit gate applied on the second qubit if the first qubit is in 
    # the state |1>
    # Inputs 
    # return: CH gate
    #check whether the control and target qubits are different
    if q_control == q_target
        error("The control and target qubits are the same")
    elseif (big_endian && q_control < q_target) || (!big_endian && q_control > q_target) 
        # Test for big-endian convention and the control qubit is the LSB 
        # |LSB .... MSB> = |q_control q_target>
        # OR 
        # Test for little-endian convention and the control qubit is the MSB
        # |MSB .... LSB> = |q_control q_target>
        # Define the CH gate
        CH = [1 0 0 0; 
              0 1 0 0; 
              0 0 1/sqrt(2) 1/sqrt(2);
              0 0 1/sqrt(2) -1/sqrt(2)]
        return CH
    else
        # Case: little-endian convention and the control qubit is the LSB
        # This is qiskit convention. 
        # |MSB .... LSB> = |q_control q_target>
        # Define the CH gate
        CH = [1 0 0 0; 
              0 1/sqrt(2) 0 1/sqrt(2); 
              0 0 1 0;
              0 1/sqrt(2) 0 -1/sqrt(2)]
        return CH
    end # end if statement for the control and target qubits
end # end CH_gate

## Controlled Rotation gates ##
function CRz_gate(q_control::Int64,q_target::Int64,lambda::Real,
    big_endian::Bool=conventions.big_endian)
    # CRz_gate()
    # two-qubit gate applied on the second qubit if the first qubit is in
    # the state |1>
    # Inputs
    # q_control::Int64: control qubit
    # q_target::Int64: target qubit
    # lambda::Float64: angle of rotation around the z-axis
    # big_endian::Bool: convention of the qubits, by default is true
    # return: CRz gate
    # check whether the control and target qubits are different
    if q_control == q_target
        error("The control and target qubits are the same")
    elseif (big_endian && q_control < q_target) || (!big_endian && q_control > q_target)
        # Test for big-endian convention and the control qubit is the LSB 
        # |LSB .... MSB> = |q_control q_target>
        # OR 
        # Test for little-endian convention and the control qubit is the MSB
        # |MSB .... LSB> = |q_control q_target>
        # Define the CRz gate
        # Updated and maintained by: Taha Selim, Nov 2026: |10> gets exp(-i lambda/2)
        CRz = [1 0 0 0; 
               0 1 0 0; 
               0 0 exp(-im*lambda/2) 0;
               0 0 0 exp(im*lambda/2)]
        return CRz
    else
        # Case: little-endian convention and the control qubit is the LSB
        # This is qiskit convention. 
        # |MSB .... LSB> = |q_control q_target>
        # Define the CRz gate
        CRz = [1 0 0 0; 
               0 exp(-im*lambda/2) 0 0; 
               0 0 1 0;
               0 0 0 exp(im*lambda/2)]
        return CRz
    end # end if statement for the control and target qubits
    end # end CRz_gate

function CRp_gate(q_control::Int64,q_target::Int64,lambda::Real,
    big_endian::Bool=conventions.big_endian)
    # Updated and maintained by: Taha Selim, Nov 2026
    # CRp_gate()
    # Controlled phase rotation gate 
    # two-qubit gate applied on the second qubit if the first qubit is in
    # the state |1>
    # Inputs
    # q_control::Int64: control qubit
    # q_target::Int64: target qubit
    # lambda::Float64: angle of rotation of the phase if both qubits are in 
    # ... the state |11>
    # big_endian::Bool: convention of the qubits, by default is true
    # return: CRp gate
    # The matrix representation of the CRp gate looks the same regardless of 
    # ... the convention used and the position of the control qubit.
    CRp = [1 0 0 0; 
           0 1 0 0; 
           0 0 1 0;
           0 0 0 exp(im*lambda)]
    return CRp
end # end CRp_gate

function CU_gate(q_control::Int64,q_target::Int64,
    theta::Real, phi::Real, lambda::Real,
    big_endian::Bool=conventions.big_endian)
    # CU_gate()
    # Controlled U rotation gate
    # two-qubit gate applied on the second qubit if the first qubit is in
    # the state |1>
    # Inputs
    # q_control::Int64: control qubit
    # q_target::Int64: target qubit
    # theta::Float64: angle of rotation around the x-axis
    # phi::Float64: angle of rotation around the y-axis
    # lambda::Float64: angle of rotation around the z-axis
    # big_endian::Bool: convention of the qubits, by default is true
    # return: CU gate
    # --> definitions of the angles need to be checked.
    # Updated and maintained by: Taha Selim, Nov 2026
    # ... checked: the target block is now U(theta,phi,lambda) as in Qiskit's
    # ... CU3Gate / CUGate(gamma=0).
    u00 = cos(theta/2); u01 = -exp(im*lambda)*sin(theta/2)
    u10 = exp(im*phi)*sin(theta/2); u11 = exp(im*(phi+lambda))*cos(theta/2)
    # check whether the control and target qubits are different
    if q_control == q_target
        error("The control and target qubits are the same")
    elseif (big_endian && q_control < q_target) || (!big_endian && q_control > q_target)
        # Test for big-endian convention and the control qubit is the LSB 
        # |LSB .... MSB> = |q_control q_target>
        # OR 
        # Test for little-endian convention and the control qubit is the MSB
        # |MSB .... LSB> = |q_control q_target>
        # Define the CU gate
        CU = [1 0 0 0; 
              0 1 0 0; 
              0 0 u00 u01;
              0 0 u10 u11 ]
        return CU
    else
        # Case: little-endian convention and the control qubit is the LSB
        # This is qiskit convention. 
        # |MSB .... LSB> = |q_control q_target>
        # Define the CU gate
        CU = [1 0 0 0; 
              0 u00 0 u01;
              0 0 1 0; 
              0 u10 0 u11 ]
        return CU
    end # end if statement for the control and target qubits
    end # end CU_gate


function Swap_gate(q_a::Int64,q_b::Int64,
    big_endian::Bool=conventions.big_endian)
    # Updated and maintained by: Taha Selim, Nov 2026
    # CSwap_gate()
    # two-qubit type gate 
    # The SWAP gate exhanges two qubits. It transforms the basis vectors as 
    # ... |q_a q_b> --> |q_b q_a>.
    # Examples: |01> --> |10>, |10> --> |01>, |00> --> |00>, |11> --> |11>.
    # Inputs
    # q_a::Int64: first qubit
    # q_b::Int64: second qubit
    # big_endian::Bool: convention of the qubits, by default is true
    # return: Swaped basis vectors.
    
    # check whether the two qubits are different
    if q_a == q_b
        error("The two qubits are the same, the SWAP gate is not applied")
    else
        # Define the Swap gate
        Swap = [1 0 0 0; 
                0 0 1 0; 
                0 1 0 0;
                0 0 0 1]
        return Swap
    end # end if statement for the control and target qubits
    end # end Swap_gate

function XX_gate(theta::Real,big_endian::Bool=conventions.big_endian)
    # Updated and maintained by: Taha Selim, Nov 2026
    # ... the gate is symmetric under the exchange of the two qubits, hence the
    # ... same matrix is valid in both conventions (no error for little-endian).
    # ... Note the IonQ-like convention: the rotation angle is pi*theta.
    # XX_gate()
    # two-qubit type gate 
    # The XX gate is a two-qubit gate that is equivalent to the product of 
    # ... two Pauli-X gates.
    # Inputs
    # theta::Float64: angle of rotation around the x-axis
    # return: XX gate
    # Define the XX gate
    if true
        XX = [cos(pi*theta/2) 0 0 -im*sin(pi*theta/2); 
              0 cos(pi*theta/2) -im*sin(pi*theta/2) 0; 
              0 -im*sin(pi*theta/2) cos(pi*theta/2) 0;
              -im*sin(pi*theta/2) 0 0 cos(pi*theta/2)]
        return XX
    else
        error("The little-endian convention is not implemented yet")
    end # end if statement
end # end XX_gate

function YY_gate(theta::Real,big_endian::Bool=conventions.big_endian)
    # Updated and maintained by: Taha Selim, Nov 2026
    # ... the gate is symmetric under the exchange of the two qubits, hence the
    # ... same matrix is valid in both conventions (no error for little-endian).
    # ... Note the IonQ-like convention: the rotation angle is pi*theta.
    # YY_gate()
    # two-qubit type gate 
    # The YY gate is a two-qubit gate that is equivalent to the product of 
    # ... two Pauli-Y gates.
    # Inputs
    # theta::Float64: angle of rotation around the y-axis
    # return: YY gate
    # Define the YY gate
    if true
        YY = [cos(pi*theta/2) 0 0 im*sin(pi*theta/2); 
              0 cos(pi*theta/2) -im*sin(pi*theta/2) 0; 
              0 -im*sin(pi*theta/2) cos(pi*theta/2) 0;
              im*sin(pi*theta/2) 0 0 cos(pi*theta/2)]
        return YY
    else
        error("The little-endian convention is not implemented yet")
    end # end if statement
end # end YY_gate

function ZZ_gate(theta::Real,big_endian::Bool=conventions.big_endian)
    # Updated and maintained by: Taha Selim, Nov 2026
    # ... the gate is symmetric under the exchange of the two qubits, hence the
    # ... same matrix is valid in both conventions (no error for little-endian).
    # ... Note the IonQ-like convention: the rotation angle is pi*theta.
    # ZZ_gate()
    # two-qubit type gate 
    # The ZZ gate is a two-qubit gate that is equivalent to the product of 
    # ... two Pauli-Z gates.
    # Inputs
    # theta::Float64: angle of rotation around the z-axis
    # return: ZZ gate
    # Define the ZZ gate
    if true
        ZZ = [exp(-im*pi*theta/2) 0 0 0; 
              0 exp(im*pi*theta/2)  0 0; 
              0 0 exp(im*pi*theta/2)  0;
              0 0 0 exp(-im*pi*theta/2)]
        return ZZ
    else
        error("The little-endian convention is not implemented yet")
    end # end if statement
end # end ZZ_gate



## three qubit gates ##
########################################

function CSwap_gate()
    # Updated and maintained by: Taha Selim, Nov 2026
    # CSwap_gate()
    # Controlled Swap gate: called Fredkin gate.
    # three-qubit type gate 
    # The CSWAP gate exhanges the second and the third qubits if the first
    # ... qubit is in the state |1>.
    # ... |q_a q_b q_c> --> |q_a q_c q_b>.
    # Examples: |010> --> |001>, |100> --> |100>, |000> --> |000>, |111> --> |111>.
    # Inputs
    # return: Swaped basis vectors.
    # Notes: the CSWAP gate should be the same in both conventions.

    # Define the CSwap gate
    CSwap = [1 0 0 0 0 0 0 0; 
             0 1 0 0 0 0 0 0; 
             0 0 1 0 0 0 0 0;
             0 0 0 1 0 0 0 0;
             0 0 0 0 1 0 0 0;
             0 0 0 0 0 0 1 0;
             0 0 0 0 0 1 0 0;
             0 0 0 0 0 0 0 1]
    return CSwap
end # end CSwap_gate

function CCX_gate(q0_control::Int64,q1_control::Int64,q_target::Int64,
    big_endian::Bool=conventions.big_endian)
    # Updated and maintained by: Taha Selim, Nov 2026
    # CCX_gate()
    # Controlled Controlled X gate: called Toffoli gate.
    # three-qubit type gate 
    # The CCX gate exhanges the second and the third qubits if the first
    # ... qubit is in the state |1>.
    # ... |q0_control q1_control q_target> --> |q0_control q1_control q_target xor q0_control q1_control>.
    # Examples: |010> --> |001>, |100> --> |100>, |000> --> |000>, |111> --> |111>.
    # Inputs
    # return: Swaped basis vectors.
    # Notes: the CCX gate should be the same in both conventions.
    # check whether the control and target qubits are different
    if q0_control == q_target || q1_control == q_target || q0_control == q1_control
        error("The control and target qubits are the same")
    elseif (big_endian && q0_control < q1_control && 
        q0_control < q_target && q1_control < q_target) || 
        (!big_endian && q0_control > q1_control && 
        q0_control > q_target && q1_control > q_target)
    # Define the CCX gate
        CCX = [1 0 0 0 0 0 0 0; 
               0 1 0 0 0 0 0 0; 
               0 0 1 0 0 0 0 0;
               0 0 0 1 0 0 0 0;
               0 0 0 0 1 0 0 0;
               0 0 0 0 0 1 0 0;
               0 0 0 0 0 0 0 1;
               0 0 0 0 0 0 1 0]
        return CCX
    else
        # Case: little-endian convention and the control qubit is the LSB
        # This is qiskit convention. 
        # |MSB .... LSB> = |q_control q_target>
        # Define the CCX gate
        CCX = [1 0 0 0 0 0 0 0; 
               0 1 0 0 0 0 0 0; 
               0 0 1 0 0 0 0 0;
               0 0 0 0 0 0 0 1;
               0 0 0 0 1 0 0 0;
               0 0 0 0 0 1 0 0;
               0 0 0 0 0 0 1 0;
               0 0 0 1 0 0 0 0]
        return CCX
    end # end if statement for the control and target qubits
end # end CCX_gate


################################################################
#### Define the structure of the quantum gates #################
################################################################

## export the functions in a structure 
"""
    qgate / q

Collection of the quantum gates of MolKet (`q = qgate()`).

* fixed single-qubit gates (2x2 matrices): `q.II, q.X, q.Y, q.Z, q.H, q.S, q.S_dag,
  q.T, q.T_dag, q.SX`;
* parametrised single-qubit gates (functions): `q.Rx(θ)`, `q.Ry(θ)`, `q.Rz(θ)`,
  `q.P(λ)` / `q.P(lambda=λ)`, `q.U(theta=θ, phi=φ, lambda=λ)`, `q.Rp(θ; pauli_gate="x")`;
* two-qubit matrices (4x4, convention aware): `q.CX(c,t)`, `q.CY(c,t)`, `q.CZ()`,
  `q.CH(c,t)`, `q.CRz(c,t,λ)`, `q.CRp(c,t,λ)`, `q.CU(c,t,θ,φ,λ)`,
  `q.C_U(c,t; theta, phi, lambda, gamma)`, `q.Swap(a,b)`, `q.XX(θ)`, `q.YY(θ)`, `q.ZZ(θ)`;
* three-qubit matrices (8x8): `q.CCX(c0,c1,t)`, `q.CSwap()`;
* constructors: `q.ctrl_gate(U)`.

In circuits use the 2x2 gates with `op`, adding control qubits with
`q1_control`/`q2_control` (e.g. `op(qc, q.X, 1, q1_control=0)` is a CNOT).

Authors: Taha Selim and Alain Chancé (2023). Updated and maintained by: Taha Selim (Nov 2026).
"""
Base.@kwdef struct qgate
    ### Define single qubit gates ###
    # Identity gate
        II::Array{Float64,2} = Matrix(I,2,2)
    # Define a general single qubit gate: a unitary gate U of dimension 2x2
        ctrl_gate::Function = ctrl_gate
    # Define general ctrl gate in big-endian 
        U::Function = U_gate
    # Define P (phase) gate of dimension 2x2, with Qiskit definition. 
        P::Function = phase_gate
    # Define general P (phase) gate of dimension 2x2
   #     Phase_U::Function = phase_gate2
    ## Define Pauli gates ## 
    # Pauli-X gate
        X::Array{Float64,2} = [0 1; 1 0]
    # Pauli-Y gate
        Y::Array{ComplexF64,2} = [0 -1im; 1im 0]
    # Pauli-Z gate
        Z::Array{Float64,2} = [1 0; 0 -1]
    ## Define Clifford gates ##
    # Hadamard gate
        H::Array{Float64,2} =(1/sqrt(2))* [1 1; 1 -1]
    # Phase gate (Pi/2 gate)
        S::Array{ComplexF64,2} = [1 0; 0 1im]
    # S_dag gate equivalent to sqrt(Z) gate
    # ... which is the conjugate transpose of S gate
    # ... and it is equivalent to P(-Pi/2) gate
        S_dag::Array{ComplexF64,2} = [1 0; 0 -1im]
    ### Define C3 gates ###
    # Define T gate or sqrt(S) equivalent to P(Pi/4) gate
        T::Array{ComplexF64,2} = [1 0; 0 exp(im*pi/4)]
    # Define T_dag gate or sqrt(S_dag) equivalent to P(-Pi/4) gate
        T_dag::Array{ComplexF64,2} = [1 0; 0 exp(-im*pi/4)]
    # sqrt(X) gate (native gate of IBM hardware)
    # Added by: Taha Selim, Nov 2026
        SX::Array{ComplexF64,2} = 0.5*[1+im 1-im; 1-im 1+im]
    ## Define standard rotation C2 gates ##
    # Define general rotation gate around the arbitrary Pauli gate
    # ... of dimension 2x2
    # The standard rotation gates are those that define rotations around 
    # the Paulis P = {X, Y, Z} gates
        Rp::Function = rotation_gate
     # Define Rx gate
        Rx::Function = Rx_gate
    # Define Ry gate
        Ry::Function = Ry_gate
    # Define Rz gate
        Rz::Function = Rz_gate
    ### Define multi qubit gates ###
    ## two qubit gates ##
    # Define general Control gate of dimension 4x4 applied on two qubits 
    # ... where the first qubit is the control qubit and the second qubit 
    # ... is the target qubit
        C_U::Function = C_U_gate
    # Define Controlled Not gate: definition depends on the convention used
    # ... "here we use the convention "big endien" or "little endien".
    # The controlled gate is applied to the second qubit
        CX::Function = CX_gate
    # Define Controlled Y gate
        CY::Function = CY_gate
    # Define Controlled Z gate
        CZ::Function = CZ_gate
    # Define Controlled Hadamard gate
        CH::Function = CH_gate
    ## Controlled Rotation gates ##
    # Define Controlled Rz gate
        CRz::Function = CRz_gate
    # Define Controlled phase rotation gate
        CRp::Function = CRp_gate
    # Define Controlled U gate
        CU::Function = CU_gate
    # Define Swap gate
        Swap::Function = Swap_gate
    ## Define Ising gates ##
        XX::Function = XX_gate
        YY::Function = YY_gate
        ZZ::Function = ZZ_gate
    ## three qubit gates ##
    # Define Controlled Controlled X gate
        CCX::Function = CCX_gate
    # Define Controlled Swap gate
        CSwap::Function = CSwap_gate
   
end # end qgate structure
    
"The collection of MolKet gates, `q = qgate()` (see [`qgate`](@ref))."
q = qgate()

end # end module quantum_gates