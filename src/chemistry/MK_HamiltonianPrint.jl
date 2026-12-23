module HamiltonianPrint
# Docs 
# © MolKet 2024, MIT License
# www.molket.io
# A module defining the HamiltonianPrint and the HamiltonianPrint functions
# It prints the Hamiltonian matrix in a readable form as well as the eigenvalues
# TSelim April 2024
# Updated and maintained by: Taha Selim, Nov 2026
#   - Hprint_fast accepts complex/sparse matrices, Evec_print is exported.

# Function module file looks up the location of a module from the method table
module_file(modu) = String(first(methods(getfield(modu, :eval))).file)

# Reference: 
# https://stackoverflow.com/questions/61440940/how-to-find-the-path-of-a-package-in-julia

#println("Load HamiltonianPrint")
#println("Using constants from file: ", module_file(constants))

using LinearAlgebra

using ..constants: cm1

export Hprint_fast, Evalues_print, Evec_print

"""
    Hprint_fast(H)

Print a Hamiltonian matrix.

Author: TSelim (April 4th 2024). Updated and maintained by: Taha Selim (Nov 2026).
"""
function Hprint_fast(H::AbstractMatrix)
    # Updated and maintained by: Taha Selim, Nov 2026
    # Print the Hamiltonian matrix in a readable form
    # Inputs
    # H : Hamiltonian matrix
    # Outputs
    # print the Hamiltonian matrix
    # TSelim April 4th 2024
    println("Hamiltonian matrix")
    show(stdout, "text/plain", all(iszero, imag.(H)) ? real.(Matrix(H)) : Matrix(H))
    println()
end # function Hprint_fast
    
"""
    Evalues_print(Ev; unit_cm1=true)

Print eigenvalues (converted from hartree to cm⁻¹ by default).

Author: TSelim (April 4th 2024). Updated and maintained by: Taha Selim (Nov 2026).
"""
function Evalues_print(Ev; unit_cm1::Bool=true)
    # Updated and maintained by: Taha Selim, Nov 2026
    # Print the eigenvalues of the Hamiltonian matrix in a readable form
    # Inputs
    # H : Hamiltonian matrix
    # Outputs
    # print the eigenvalues of the Hamiltonian matrix
    # TSelim April 4th 2024
    println("Eigenvalues of the Hamiltonian matrix")
    eigvals_H=Ev
    # make sure the eigenvalues are real and no imaginary part
    #if imag(eigvals_H[1]) != 0
    #    println("Eigenvalues have imaginary part")
    #    println("Check the Hamiltonian matrix")
    #end
    # make the eigenvalues real
    eigvals_H = real(eigvals_H)
    if unit_cm1
        show(stdout, "text/plain", eigvals_H/cm1)
    else
        show(stdout, "text/plain", eigvals_H)
    end
    println()
end # function Eigenprint_fast

"""
    Evec_print(V, num)

Print the first `num` eigenvectors (columns of `V`).

Author: TSelim (April 30th 2024). Updated and maintained by: Taha Selim (Nov 2026).
"""
function Evec_print(V,num)
    # Updated and maintained by: Taha Selim, Nov 2026
    # Print the eigenvectors of the Hamiltonian matrix in a readable form
    # Inputs
    # H : Hamiltonian matrix
    # num: number of eigenvectors to print starting from the lowest
    # Outputs
    # print the eigenvectors of the Hamiltonian matrix
    # TSelim April 30th 2024
    println("Eigenvectors of the Hamiltonian matrix")
    # print them in a readable form as vectors 
    for i in 1:num
        println("Eigenvector number: ", i)
        show(stdout, "text/plain", V[:,i])
    end
    #show(stdout, "text/plain", V)
end # function Evec_print

end # module HamiltonianPrint


