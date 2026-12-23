module custom_functions
# This module contains special or custom functions for general tasks in julia.
# © MolKet 2023, MIT License — www.molket.io
# ==================================================================
# Author: Taha Selim
# Updated and maintained by: Taha Selim, Nov 2026
# ==================================================================

using LinearAlgebra
using SparseArrays

export MK_sortrows, str2int, str2bin, eye, def_matrix, is_unitary

"""
    MK_sortrows(A) -> (A_sorted, A_sorted_indices)

Sort the rows of the matrix `A` lexicographically and return the sorted matrix
together with the permutation (as an `n×1` matrix, so that the legacy call
`A[ind[:,1],:]` keeps working).

Author: Taha Selim. Updated and maintained by: Taha Selim (Nov 2026) —
the permutation is now the *row* permutation (`sortperm(A, dims=1)` used before
returned column-wise linear indices, which scrambled the little-endian tables).
"""
function MK_sortrows(A::AbstractMatrix)
    # sort the rows of the matrix A and export the sorting indices
    # A::Array{Float64,2}: matrix to be sorted
    # return: sorted matrix and sorting indices
    # more references over the sorting
    # Author: Taha Selim
    # Updated and maintained by: Taha Selim, Nov 2026
    # https://docs.julialang.org/en/v1/base/sort/
    perm = sortperm(collect(eachrow(A)))
    A_sorted = A[perm, :]
    A_sorted_indices = reshape(perm, :, 1)
    return A_sorted, A_sorted_indices
end # end sortrows

"""
    str2int(s) -> Int

Convert a bit string such as `"101"` to the integer it represents (MSB first).

Author: Taha Selim (2023-12-28). Updated and maintained by: Taha Selim (Nov 2026).
"""
function str2int(s)
    # convert string to integer
    # Author: Taha Selim
    # Date: 2023-12-28
    # Updated and maintained by: Taha Selim, Nov 2026 (tested, see test/runtests.jl)
    n = length(s)
    r = 0
    for i in 1:n
        r = r + parse(Int64, s[i])*2^(n-i)
    end
    return r
end

"""
    str2bin(s) -> Vector{Int}

Convert a bit string such as `"101"` to the vector `[1, 0, 1]`.

Author: Taha Selim (2023-12-28). Updated and maintained by: Taha Selim (Nov 2026).
"""
function str2bin(s)
    # convert string to binary form
    # Author: Taha Selim
    # Date: 2023-12-28
    # Updated and maintained by: Taha Selim, Nov 2026 (tested, see test/runtests.jl)
    n = length(s)
    r = zeros(Int64, n)
    for i in 1:n
        r[i] = parse(Int64, s[i])
    end
    return r
end

"""
    eye(n) -> Matrix{Float64}

Identity matrix of size `n×n`.

Author: Taha Selim. Updated and maintained by: Taha Selim (Nov 2026).
"""
function eye(n::Int)
    # create an identity matrix of size n
    # n::Int: size of the identity matrix
    # return: identity matrix of size n
    II = Matrix{Float64}(I,n,n)
    return II
end # end eye


"""
    def_matrix(nr, nc)

Zero-filled `nr×nc` matrix that can hold `Int64`, `Float64` or `ComplexF64` entries.

Author: Taha Selim. Updated and maintained by: Taha Selim (Nov 2026).
"""
function def_matrix(nr,nc)
    # define a matrix of size nr x nc
    # nr: number of rows
    # nc: number of columns
    # return: matrix of size nr x nc
    # used as W = def_matrix(2,2), for example:
    # W[1,1] = 1
    # W[1,2] = 2.2
    # W[2,1] = 3.3
    #W[2,2] = 1.0 + 2.0im
    M_2D =  Matrix{Union{Int64, Float64, ComplexF64}}(undef, nr, nc)
    # fill the matrix with zeros
    M_2D .= 0
    return M_2D
end # end matrix_def

"""
    is_unitary(U; atol=1e-10) -> Bool

Check `U'U ≈ I` with an *absolute* tolerance.

Author: Taha Selim, Nov 2026 (new helper; replaces the per-module
`isapprox(UU, II, rtol=1e-16)` tests which rejected valid gates such as `H`).
"""
function is_unitary(U; atol::Real=1e-10)
    # Author: Taha Selim, Nov 2026
    r, c = size(U)
    r == c || return false
    return isapprox(U'*U, Matrix(I, r, c); atol=atol)
end

end # module
