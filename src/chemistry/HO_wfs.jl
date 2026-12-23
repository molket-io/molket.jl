module HO_WFs
# Docs
# © MolKet 2024, MIT License
# www.molket.io
# A module defining the harmonic oscillator wave functions
# used in the quantum molecular dynamics simulations
# and the quantum algorithms

# Author: TSelim April 2024
# Updated and maintained by: Taha Selim, Nov 2026
#   - HO_wfs1D used the normalisation 1/sqrt(2^n n!) of the *highest* order n for
#     all the orders 0..n (only psi_n was normalised). Every order is now
#     normalised, using the stable three-term recursion of the normalised
#     Hermite functions (no factorial overflow for n > 20).

using LinearAlgebra

using ..MK_SpecialPolynomials: ghermite

export HO_wfs1D, HO_wfs1De

"""
    HO_wfs1D(n, x; omega=1.0, mu=1.0) -> Vector{Float64}

Values `[ψ_0(x), ψ_1(x), …, ψ_n(x)]` of the normalised harmonic-oscillator wave
functions (atomic units, ħ = 1). With the defaults `omega = mu = 1`, `x` is the
dimensionless normal coordinate `Q = sqrt(mu*omega) x`.

Author: TSelim (April 4th 2024). Updated and maintained by: Taha Selim (Nov 2026).
"""
function HO_wfs1D(n::Int64,x;omega::Float64=1.0,mu::Float64=1.0)
    # Harmonic oscillator wave functions
    # Inputs
    # n    : degree
    # x    : the point
    # omega: frequency
    # mu   : mass
    # Outputs
    # psi_n(x) : wave function
    # default is omega = mu = 1.0 which means calculating the wavefunctions in terms
    # of the unitless coordinates Q = sqrt(mu*omega)*x
    # Reference:
    # https://en.wikipedia.org/wiki/Hermite_polynomials
    # https://en.wikipedia.org/wiki/Harmonic_oscillator
    # TSelim April 4th 2024
    # Updated and maintained by: Taha Selim, Nov 2026
    # psi_0 = (mu*omega/pi)^(1/4) exp(-mu*omega*x^2/2)
    # psi_k = sqrt(2/k) y psi_{k-1} - sqrt((k-1)/k) psi_{k-2},  y = sqrt(mu*omega) x
    const_muomega = mu*omega # assuming that hbar = 1 becuase of atomic units
    y = sqrt(const_muomega)*x
    psi = zeros(Float64, n+1)
    psi[1] = (const_muomega)^(1/4) * pi^(-1/4) * exp(-y^2/2)
    if n >= 1
        psi[2] = sqrt(2.0) * y * psi[1]
    end
    for k in 2:n
        psi[k+1] = sqrt(2/k) * y * psi[k] - sqrt((k-1)/k) * psi[k-1]
    end
    return psi
end # function HO_wfs1D


"""
    HO_wfs1De(n, x; omega=1.0, mu=1.0) -> Vector{Float64}

Same as [`HO_wfs1D`](@ref) but **without** the Gaussian factor `exp(-y²/2)`, to be
used with Gauss–Hermite quadratures whose weights already contain `exp(-y²)`
(`Σ_i w_i ψ̃_m(x_i) ψ̃_n(x_i) = δ_mn` with the *unadjusted* weights).

Author: TSelim (May 15th 2024). Updated and maintained by: Taha Selim (Nov 2026).
"""
function HO_wfs1De(n::Int64,x;omega::Float64=1.0,mu::Float64=1.0)
    # Harmonic oscillator wave functions without the exponential part
    # to be used in numerical integration using quadrature methods like
    # Gauss-Hermite quadrature
    # TSelim April 4th 2024
    # TSelim May 15th 2024
    # Updated and maintained by: Taha Selim, Nov 2026 (normalised per order)
    const_muomega = mu*omega
    y = sqrt(const_muomega)*x
    return HO_wfs1D(n, x; omega=omega, mu=mu) .* exp(y^2/2)
end # function HO_wfs1D

end # module
