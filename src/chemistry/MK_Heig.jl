module MK_Heig

# Docs
# © MolKet 2024, MIT License
# www.molket.io
# A module defining the eigenvalus and eigenvectors of the Hamiltonian
# used in the quantum molecular dynamics simulations

# Author: TSelim April 2024
# Updated and maintained by: Taha Selim, Nov 2026
#   - Heig diagonalises Hermitian matrices with a Hermitian solver (real,
#     sorted eigenvalues; complex matrices built from a_Op/adag_Op made
#     H_1Dstruct fail because V was declared Array{Float64}).
#   - H_ho1D: wave functions are built with the (now correctly normalised) HO
#     functions; the eigenvectors are made real when the Hamiltonian is real.
#   - prob_hoWFs used undefined variables (gausslegendre, N, qnum_max); it now
#     checks the orthonormality of the basis with a Gauss-Hermite quadrature.

using LinearAlgebra

using ..MK_SpecialPolynomials: ghermite
using ..custom_functions: def_matrix, MK_sortrows, eye
using ..HO_WFs: HO_wfs1D, HO_wfs1De
using ..MK_GaussQuadratures: guass_hermite_quadratures

export Heig, H_ho1D, H_1Dstruct, prob_hoWFs


"""
    Heig(H_mat) -> (Ev, V)

Eigenvalues (ascending) and eigenvectors (columns) of the Hamiltonian matrix.
Hermitian matrices are diagonalised with a Hermitian solver; real symmetric
input gives real eigenvectors.

Author: TSelim (April 30th 2024). Updated and maintained by: Taha Selim (Nov 2026).
"""
function Heig(H_mat)
    # Eigenvalues and eigenvectors of the Hamiltonian
    # Inputs
    # H_mat : Hamiltonian matrix
    # Outputs
    # Ev     : Eigenvalues
    # V     : Eigenvectors
    # TSelim April 30th 2024
    # Updated and maintained by: Taha Selim, Nov 2026
    H = Matrix(H_mat)
    if ishermitian(H) || isapprox(H, H'; atol=1e-12)
        H = (H + H') / 2
        if all(abs.(imag.(H)) .< 1e-14)
            Ev, V = eigen(Symmetric(real.(H)))
        else
            Ev, V = eigen(Hermitian(H))
        end
    else
        Ev, V = eigen(H)
    end
    return Ev, V
end # function Heig

"""
    H_1Dstruct

Result of [`H_ho1D`](@ref): quantum numbers `qnum`, eigenvalues `Ev`,
eigenvectors `V` (columns, in the HO basis), wave functions `WFs` on the grid
`Qvec` (rows: grid points, columns: states).

Author: TSelim (April 2024). Updated and maintained by: Taha Selim (Nov 2026).
"""
mutable struct H_1Dstruct
    qnum::Array{Int64,1} # qnum = [n1;n2;n3,...]
    Ev::Array{Float64,1} # Eigenvalues
    V::Array{<:Number,2} # Eigenvectors
    WFs:: Array{<:Number,2} # wave functions
    Qvec::Array{Float64,1} # Qgrid
end

#function H_ho1D(H_mat,qnum, Qgrid; WFbas_key::String="HO",quad_key::Bool=false)
"""
    H_ho1D(H_mat, qnum, Qgrid; WFbas_key="HO") -> H_1Dstruct

Diagonalise a 1D Hamiltonian given in the harmonic-oscillator basis `qnum`
(e.g. `0:N-1`) and evaluate the eigenfunctions on the grid `Qgrid`
(dimensionless normal coordinate).

Author: TSelim (April 30th 2024). Updated and maintained by: Taha Selim (Nov 2026).
"""
function H_ho1D(H_mat,qnum, Qgrid; WFbas_key::String="HO")

    # Hamiltonian of the 1D harmonic oscillator diagonalized in harmonic oscillator basis
    # Eigenvalues and eigenvectors of the Hamiltonian and the vector of
    # the harmonic oscillator wave functions with their quantum numbers
    # Inputs
    # H_mat : Hamiltonian matrix
    # qnum  : quantum numbers, 1D vector of quantum numbers
    #       qnum = [n1;n2;n3,...]
    # Outputs
    # Ev     : Eigenvalues
    # V     : Eigenvectors
    # psi_n  : wave functions, could be harmonic or anharmonic
    # TSelim April 30th 2024
    # Updated and maintained by: Taha Selim, Nov 2026
    # Get the eigenvalues and eigenvectors of the Hamiltonian
    Ev, V = Heig(H_mat)
    # Check if the size of the qnum matches the size of the Hamiltonian matrix
    if size(H_mat,1) != length(qnum)
        error("The size of the Hamiltonian matrix ($(size(H_mat,1))) does not match the size of qnum ($(length(qnum)))")
    end
    qnum = collect(Int, qnum)
    # Check the maximum quantum number
    qnum_max = maximum(qnum)
    # Check the length of the Qgrid
    Qn = length(Qgrid)
    # Check the length of the qnum
    N = length(qnum)
    # initializes the wave functions
    WFs_ho = zeros(Float64, Qn, N)
    # Evaluate the wave functions based on the basis key
    if WFbas_key == "HO"
        for i in 1:Qn
            # rows are the Q values & columns are n
            WFs_ho[i,:] = HO_wfs1D(qnum_max,Qgrid[i])[qnum .+ 1]
        end
    else
        error("Unknown basis key $WFbas_key (only \"HO\" is implemented)")
    end
    # multiply the coefficients of the eigenvectors with the ho wavefunctions
    WFs = WFs_ho * V

    return H_1Dstruct(qnum,real.(Ev),V,WFs,collect(Float64, Qgrid))
end # function H_ho1D

# A function to check the probability of the wave functions
"""
    prob_hoWFs(nquad; nmax=nquad-1, WFbas_key="HO") -> (S, Qgrid, Wgrid)

Overlap matrix `S_mn = ∫ ψ_m ψ_n dQ` of the HO functions `0..nmax`, computed with
an `nquad`-point Gauss–Hermite quadrature. `S ≈ I` checks the normalisation.

Author: TSelim (May 15th 2024). Updated and maintained by: Taha Selim (Nov 2026).
"""
function prob_hoWFs(nquad::Int64; nmax::Int=nquad-1, WFbas_key::String="HO")
    # a function to check the total probability and normalization of the wave functions
    # of harmonic oscillators
    # Inputs
    # nquad: number of quadrature points
    # Outputs
    # prob : probability of the wave functions
    # TSelim May 15th 2024
    # Updated and maintained by: Taha Selim, Nov 2026
    # First getting the quadrature points and (adjusted) weights
    Qgrid, Wgrid, _, _ = guass_hermite_quadratures(nquad)
    WFs_ho = zeros(nquad, nmax+1)
    if WFbas_key == "HO"
        for i in 1:nquad
            WFs_ho[i,:] = HO_wfs1D(nmax, Qgrid[i])
        end
    end
    # multiply the evaluation of prob of the wave functions with the weights
    S = WFs_ho' * Diagonal(Wgrid) * WFs_ho
    return S, Qgrid, Wgrid
end # function prob_hoWFs

end # module MK_Heig
