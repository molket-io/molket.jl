module hydrogen3D
# © MolKet 2024, MIT License — www.molket.io
# Hydrogen atom wave functions (2D and 3D)
# ==================================================================
# Author: Taha Selim
# Updated and maintained by: Taha Selim, Nov 2026
#   - psi_3Dhydrogen returned the 2D eigenvalue -1/(2(n+1/2)^2); the 3D
#     energy is -Z^2/(2 n^2).
#   - the module now uses the single copy of MK_SphericalHarmonics/MK_SpecialPolynomials.
# ==================================================================

using SpecialFunctions
using AssociatedLegendrePolynomials
using LinearAlgebra

using ..MK_SphericalHarmonics: Ylm, Clm, Slm
using ..MK_SpecialPolynomials: laguerre, glaguerre

export psi_2Dhydrogen, psi_3Dhydrogen

"""
    psi_2Dhydrogen(n, m, r, theta) -> (psi, E)

2D hydrogen atom wave function and energy `E = -1/(2(n+1/2)^2)` (atomic units).
Reference: H. H. S. Chan et al., Sci. Adv. 9, eabo7484 (2023).

Author: Taha Selim. Updated and maintained by: Taha Selim (Nov 2026).
"""
function psi_2Dhydrogen(n::Int64, m::Int64, r::Float64, theta::Float64)
    # 2D hydrogen atom wave function
    # Reference:
    # Hans Hon Sang Chan et al.,
    # Grid-based methods for chemistry simulations on a quantum computer.
    #Sci. Adv.9, eabo7484 (2023).
    #DOI:10.1126/sciadv.abo7484,
    # https://www.science.org/doi/10.1126/sciadv.abo7484
    # Author: Taha Selim
    # Updated and maintained by: Taha Selim, Nov 2026
    q0 = 1/(n+0.5)
    norm = sqrt((q0^3 * factorial(n - abs(m)))/(pi*factorial(n+abs(m))))
    fac_q0 = (2*q0*r)^abs(m)
    fac_L = glaguerre(n-abs(m),2*abs(m),2*q0*r)
    fac_eq0 = exp(-q0*r)
    fac_th = exp(1im*m*theta)
    psi_2Dhydrogen = norm * fac_q0 * fac_L * fac_eq0 * fac_th

    Eigs = -1/(2*(n+0.5)^2)
    return psi_2Dhydrogen, Eigs
end # function psi_2Dhydrogen

"""
    psi_3Dhydrogen(n, l, m, r, theta, phi) -> (psi, E)

3D hydrogen atom wave function `R_nl(r) Y_lm(θ,φ)` and energy `E = -1/(2n²)`.

Author: Taha Selim. Updated and maintained by: Taha Selim (Nov 2026).
"""
function  psi_3Dhydrogen(n::Int64,l::Int64, m::Int64, r::Float64,
                         theta::Float64, phi::Float64)
    # 3D hydrogen atom wave function
    # Reference:
    # Hans Hon Sang Chan et al.,
    # Grid-based methods for chemistry simulations on a quantum computer.
    #Sci. Adv.9, eabo7484 (2023).
    # Author: Taha Selim
    # Updated and maintained by: Taha Selim, Nov 2026
    z = 1 # the center nuclear charge
    norm1 = (2*z/n)^3
    norm2 = factorial(n-l-1)/(2*n*factorial(n+l))
    norm = sqrt(norm1*norm2)
    term_z = ((2*z*r)/n)^l
    term_ez = exp(-z*r/n)
    term_L = glaguerre(n-l-1,2*l+1,2*z*r/n)
    term_Y = Ylm(l,m,theta,phi)
    psi_3Dhydrogen = norm*term_z*term_ez*term_L*term_Y
    Eigs = -z^2/(2*n^2)
    return psi_3Dhydrogen, Eigs
end # function psi_3Dhydrogen

end # module 3Dhydrogen
