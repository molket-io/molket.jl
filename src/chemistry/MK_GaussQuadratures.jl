module MK_GaussQuadratures
## Module to compute the Gauss quadratures with the associated weights
# Docs
# © MolKet 2023, MIT License
# www.molket.io
# A module defining the Gauss quadratures
# used in the quantum molecular dynamics simulations
# and the quantum algorithms
# ==================================================================
# Author: Taha Selim
# Updated and maintained by: Taha Selim, Nov 2026
#   - guass_hermite_quadratures: the scaled grid was re + xt instead of
#     re + xt/alpha (as documented in the function).
#   - new correctly spelled alias gauss_hermite_quadratures.
#   - guass_laguerre_quadratures implemented (Golub-Welsch).
# ==================================================================

using LinearAlgebra
using SpecialFunctions

using ..MK_SpecialPolynomials: laguerre, glaguerre

export guass_hermite_quadratures, gauss_hermite_quadratures,
       guass_laguerre_quadratures, gauss_laguerre_quadratures


# Gauss-Hermite quadrature
# Function to compute the Gauss-Hermite quadrature with the associated weights
"""
    guass_hermite_quadratures(n, mu=1.0, omega=1.0, re=0.0) -> (xt, wt, grid, weight)

`n`-point Gauss–Hermite quadrature (Golub–Welsch). `xt, wt` are the points and the
*adjusted* weights (`wt = w·exp(x²)`, so that `Σ wt f(xt) ≈ ∫ f(x) dx` for
functions that already contain the Gaussian, like HO wave functions). `grid`,
`weight` are scaled for a HO of mass `mu`, frequency `omega`, centred at `re`:
`grid = re + xt/α`, `weight = wt/α`, `α = sqrt(mu*omega)`.

Author: Taha Selim. Updated and maintained by: Taha Selim (Nov 2026).
"""
function guass_hermite_quadratures(n::Int64,mu::Float64=1.0,omega::Float64=1.0,re::Float64=0.0)
    # Gauss-Hermite quadrature
    # Function to compute the Gauss-Hermite quadrature with the associated weights
    # Inputs
    # n     : degree
    # mu    : the mass (reduced mass) of the oscillator
    # omega : the harmonic frequency
    # re    : the equilibrium distance/bond length
    # Outputs
    # x     : the points
    # w     : the weights
    # xx    : the points scaled by alpha = sqrt(mu*omega)
    # ww    : the weights scaled by alpha = sqrt(mu*omega)
    # Reference:
    # https://en.wikipedia.org/wiki/Gaussian_quadrature
    # Author: Taha Selim
    # Updated and maintained by: Taha Selim, Nov 2026

    # Notes:
    #  Defaults: mu=1, omega=1, re=0
    # Here the points and weights are scaled:
    # α       = sqrt(MU*OMEGA)
    # grid   = re + XT/α
    # weight = WT/α

    #  This is exact for <i|r|j> for harmonic oscillator
    # functions for mass (mu) and frequence (omega)
    # Note: omega = sqrt(k/mu), for potential
    # 0.5 * k * (r-re)²
    # First compute the scaling factor
    alpha = sqrt(mu*omega)
    x     = diagm(1 => sqrt.(0.5*(1:n-1)))
    xt, U = eigen(Symmetric(x+x'))
    # calculating the weights
    wt      = sqrt(pi)*(U[1,:]).^2 .* exp.(xt.^2)
    # scaling and shifting
    # Updated and maintained by: Taha Selim, Nov 2026 (was re .+ xt)
    xt2     = re .+ xt ./ alpha
    wt2     = wt/alpha
    return xt, wt, xt2, wt2
end # function guass_hermite_quadratures

"Correctly spelled alias of [`guass_hermite_quadratures`](@ref). Taha Selim, Nov 2026."
gauss_hermite_quadratures(args...) = guass_hermite_quadratures(args...)

# Gauss-Laguerre quadrature
"""
    guass_laguerre_quadratures(n, alpha=0.0, adjusted=true) -> (xt, wt)

`n`-point generalised Gauss–Laguerre quadrature for the weight `x^alpha e^{-x}`.
With `adjusted=true` the weights are multiplied by `x^{-alpha} e^{x}`, so that
`Σ wt f(xt) ≈ ∫_0^∞ f(x) dx`.

Author: Taha Selim. Updated and maintained by: Taha Selim (Nov 2026) — was a stub.
"""
function guass_laguerre_quadratures(n,alpha::Float64=0.0,adjusted::Bool=true)
    #G_LAGUERRE Gauss-Laguerre quadrature
    #  [XT, WT] = G_LAGUERRE(N) returns an N-point Gauss-Laguerre
    #  quadrature with "adjusted weights".
    #  See also: G_HERM for Gauss-Hermite
    #  https://keisan.casio.com/exec/system/1281279441
    # Author: Taha Selim
    # Updated and maintained by: Taha Selim, Nov 2026 (Golub-Welsch implementation)
    d  = [2i - 1 + alpha for i in 1:n]
    od = [sqrt(i*(i + alpha)) for i in 1:n-1]
    xt, U = eigen(SymTridiagonal(d, od))
    wt = gamma(alpha + 1) .* (U[1,:]).^2
    if adjusted
        wt = wt .* exp.(xt) .* xt.^(-alpha)
    end
    return xt, wt
end # function guass_laguerre_quadratures

"Correctly spelled alias of [`guass_laguerre_quadratures`](@ref). Taha Selim, Nov 2026."
gauss_laguerre_quadratures(args...) = guass_laguerre_quadratures(args...)

end # module
