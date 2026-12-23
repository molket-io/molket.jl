module MK_SincDVR
# © MolKet 2026, MIT License — www.molket.io
# Sinc-DVR (discrete variable representation) of one-dimensional vibrational
# Hamiltonians along a normal coordinate, with the rotational term of a linear
# molecule:
#
#     H = -1/(2 mu) d²/dQ² + j(j+1) / (2 I(Q)) + V(Q)
#
# with mu = Σ_i c_i² m_i and I(Q) = Σ_i m_i (z_i^e + c_i Q)², the monomer
# Hamiltonian of T. Selim, A. Christianen, A. van der Avoird, G. C. Groenenboom,
# J. Chem. Phys. 155, 034105 (2021) (MC-DWBA paper, CO2 symmetric and
# asymmetric stretch). The kinetic energy is the Colbert–Miller sinc-DVR,
# J. Chem. Phys. 96, 1982 (1992).
#
# With 2^n grid points the DVR basis maps one-to-one onto the computational
# basis of n qubits: grid point i is the basis state |i>, and the amplitudes of
# a qubit state are the DVR amplitudes chi_v(Q_i) sqrt(dQ) of a wave function.
#
# The module also contains what is needed around it, without external
# packages: harmonic and tabulated (cubic-spline) potentials.
# ==================================================================
# Author: Taha Selim, Dec 2026
# Maintained by: Taha Selim
# ==================================================================

using LinearAlgebra
using DelimitedFiles

using ..constants: amu, Ang, au2cm1

export VibMode, co2_mode, reduced_mass, harmonic_frequency, moment_of_inertia,
       CubicSpline, spline_derivative, HarmonicPotential, TabulatedPotential, read_potential,
       sinc_dvr_kinetic, sinc_dvr_grid, DVRHamiltonian, dvr_hamiltonian, dvr_matrix,
       dvr_solve, dvr_wavefunction, dvr_fix_signs, dvr_transition_matrix

# ----------------------------------------------------------------------------
# normal modes
# ----------------------------------------------------------------------------
"""
    VibMode(name, coeffs, k_harm, masses, z_eq)

A stretch normal mode of a linear molecule: atomic displacements
`Δz_i = coeffs[i] * Q` (bohr), harmonic force constant `k_harm` (E_h a0⁻²),
atomic `masses` (u) and equilibrium positions `z_eq` (bohr) on the molecular axis.

Author: Taha Selim, Dec 2026.
"""
struct VibMode
    name::String
    coeffs::Vector{Float64}
    k_harm::Float64
    masses::Vector{Float64}
    z_eq::Vector{Float64}
end

const _M_O16 = 15.99491461957
const _M_C12 = 12.0
const _RE_CO = 1.162 * Ang       # CO2 equilibrium C–O bond length (bohr)

"""
    co2_mode(which = :nu1) -> VibMode

CO2 stretch modes with the CCSD(T)/aug-cc-pVQZ parameters of the MC-DWBA paper:
`:nu1` symmetric stretch (c1 = -c3 = 0.17678 a0, k = 0.06855 E_h a0⁻², 1346.1 cm⁻¹),
`:nu3` asymmetric stretch (c1 = c3 = 0.09235, c2 = -0.24604 a0, k = 0.2196, 2408.7 cm⁻¹).

Author: Taha Selim, Dec 2026.
"""
function co2_mode(which::Symbol=:nu1)
    # Author: Taha Selim, Dec 2026
    m = [_M_O16, _M_C12, _M_O16]
    z = [_RE_CO, 0.0, -_RE_CO]
    which == :nu1 && return VibMode("nu1", [0.17678, 0.0, -0.17678], 0.06855, m, z)
    which == :nu3 && return VibMode("nu3", [0.09235, -0.24604, 0.09235], 0.2196, m, z)
    error("co2_mode: unknown mode $which (use :nu1 or :nu3)")
end

"Effective mass `Σ c_i² m_i` of the mode in electron masses (≈ 1 u). Taha Selim, Dec 2026."
reduced_mass(mode::VibMode) = amu * sum(mode.coeffs .^ 2 .* mode.masses)
"Harmonic frequency `sqrt(k/mu)` in hartree. Taha Selim, Dec 2026."
harmonic_frequency(mode::VibMode) = sqrt(mode.k_harm / reduced_mass(mode))
"Instantaneous moment of inertia `I(Q) = Σ m_i (z_i^e + c_i Q)²` in atomic units. Taha Selim, Dec 2026."
moment_of_inertia(mode::VibMode, Q::Real) =
    amu * sum(mode.masses .* (mode.z_eq .+ mode.coeffs .* Q) .^ 2)

# ----------------------------------------------------------------------------
# cubic spline (natural boundary conditions)
# ----------------------------------------------------------------------------
"""
    CubicSpline(x, y)

Natural cubic spline through the points `(x, y)` (`x` strictly increasing).
`s(t)` evaluates it; [`spline_derivative`](@ref) gives the first or second
derivative.

Author: Taha Selim, Dec 2026.
"""
struct CubicSpline
    x::Vector{Float64}
    y::Vector{Float64}
    m::Vector{Float64}      # second derivatives at the knots
end

function CubicSpline(x::AbstractVector, y::AbstractVector)
    # Author: Taha Selim, Dec 2026
    n = length(x)
    n == length(y) || error("CubicSpline: x and y have different lengths")
    n >= 3 || error("CubicSpline needs at least 3 points")
    x = Float64.(x); y = Float64.(y)
    all(diff(x) .> 0) || error("CubicSpline: x must be strictly increasing")
    h = diff(x)
    dl = h[2:end-1]
    d = 2 .* (h[1:end-1] .+ h[2:end])
    rhs = 6 .* (diff(y)[2:end] ./ h[2:end] .- diff(y)[1:end-1] ./ h[1:end-1])
    m = zeros(n)
    m[2:end-1] = n == 3 ? rhs ./ d : SymTridiagonal(d, dl) \ rhs
    return CubicSpline(x, y, m)
end

function _interval(s::CubicSpline, t::Real)
    return clamp(searchsortedlast(s.x, t), 1, length(s.x) - 1)
end

function (s::CubicSpline)(t::Real)
    i = _interval(s, t)
    h = s.x[i+1] - s.x[i]; a = (s.x[i+1] - t) / h; b = (t - s.x[i]) / h
    return a*s.y[i] + b*s.y[i+1] + ((a^3 - a)*s.m[i] + (b^3 - b)*s.m[i+1]) * h^2 / 6
end

"""
    spline_derivative(s, t; order=1)

First (`order=1`) or second (`order=2`) derivative of a [`CubicSpline`](@ref) at `t`.

Author: Taha Selim, Dec 2026.
"""
function spline_derivative(s::CubicSpline, t::Real; order::Int=1)
    # Author: Taha Selim, Dec 2026
    i = _interval(s, t)
    h = s.x[i+1] - s.x[i]; a = (s.x[i+1] - t) / h; b = (t - s.x[i]) / h
    order == 2 && return a*s.m[i] + b*s.m[i+1]
    order == 1 || error("spline_derivative: order must be 1 or 2")
    return (s.y[i+1] - s.y[i]) / h + (-(3a^2 - 1)*s.m[i] + (3b^2 - 1)*s.m[i+1]) * h / 6
end

# ----------------------------------------------------------------------------
# potentials (callables returning hartree)
# ----------------------------------------------------------------------------
"""
    HarmonicPotential(k)

`V(Q) = k Q²/2` with the force constant `k` in E_h a0⁻².

Author: Taha Selim, Dec 2026.
"""
struct HarmonicPotential
    k::Float64
end
(p::HarmonicPotential)(Q::Real) = 0.5 * p.k * Q^2
Base.show(io::IO, p::HarmonicPotential) = print(io, "harmonic potential (k = ", p.k, " Eh/a0^2)")

"""
    TabulatedPotential(Q, V; energy_unit=:hartree, shift_minimum=true, name="tabulated")

Potential from tabulated *ab initio* points, interpolated with a cubic spline.
This is the slot for e.g. the 29-point CCSD(T) scan of the MC-DWBA paper.
`energy_unit` is `:hartree` or `:cm1`. With `shift_minimum` the minimum of the
spline is subtracted (absolute energies can be given). Outside the scanned
range the curve is continued quadratically (never turning over), so a DVR grid
may extend slightly beyond the scan.

Author: Taha Selim, Dec 2026.
"""
struct TabulatedPotential
    spline::CubicSpline
    vmin::Float64
    name::String
end

function TabulatedPotential(Q::AbstractVector, V::AbstractVector; energy_unit::Symbol=:hartree,
                            shift_minimum::Bool=true, name::String="tabulated")
    # Author: Taha Selim, Dec 2026
    p = sortperm(Q)
    Qs = Float64.(Q[p]); Vs = Float64.(V[p])
    energy_unit == :cm1 && (Vs = Vs ./ au2cm1)
    energy_unit in (:hartree, :cm1) || error("TabulatedPotential: energy_unit must be :hartree or :cm1")
    s = CubicSpline(Qs, Vs)
    vmin = shift_minimum ? minimum(s(t) for t in range(Qs[1], Qs[end], length=20001)) : 0.0
    return TabulatedPotential(CubicSpline(Qs, Vs .- vmin), vmin, name)
end

function (p::TabulatedPotential)(Q::Real)
    s = p.spline
    lo, hi = s.x[1], s.x[end]
    lo <= Q <= hi && return s(Q)
    edge = Q < lo ? lo : hi
    d = Q - edge
    curv = max(spline_derivative(s, edge; order=2), 0.0)
    return s(edge) + spline_derivative(s, edge) * d + 0.5 * curv * d^2
end
Base.show(io::IO, p::TabulatedPotential) =
    print(io, p.name, " potential (", length(p.spline.x), " points, Q in [",
          p.spline.x[1], ", ", p.spline.x[end], "])")

"""
    read_potential(path; energy_unit=:hartree, kwargs...) -> TabulatedPotential

Read a text file with two columns `Q  V(Q)` (lines starting with `#` are comments).

Author: Taha Selim, Dec 2026.
"""
function read_potential(path::AbstractString; energy_unit::Symbol=:hartree, kwargs...)
    # Author: Taha Selim, Dec 2026
    data = readdlm(path, Float64; comments=true, comment_char='#')
    size(data, 2) >= 2 || error("$path: expected two columns (Q, V)")
    return TabulatedPotential(data[:, 1], data[:, 2]; energy_unit=energy_unit,
                              name="tabulated:" * basename(path), kwargs...)
end

# ----------------------------------------------------------------------------
# sinc-DVR
# ----------------------------------------------------------------------------
"""
    sinc_dvr_kinetic(n, dq, mu) -> Matrix

Colbert–Miller sinc-DVR kinetic energy on `n` equidistant points with spacing `dq`:
`T_ii = π²/(6 mu dq²)`, `T_ij = (-1)^(i-j) / (mu dq² (i-j)²)` (atomic units).

Author: Taha Selim, Dec 2026.
"""
function sinc_dvr_kinetic(n::Int, dq::Real, mu::Real)
    # Author: Taha Selim, Dec 2026
    T = zeros(n, n)
    for i in 1:n, j in 1:n
        T[i, j] = i == j ? pi^2 / 3 : 2 * (-1.0)^(i - j) / (i - j)^2
    end
    return T ./ (2 * mu * dq^2)
end

"""
    sinc_dvr_grid(mode, n) -> Vector

Equidistant grid of `n` points centred at `Q = 0` with spacing
`dQ = sqrt(2π/n) a` (`a` = harmonic length): the same reach in position and in
momentum, which is optimal for oscillator-like states.

Author: Taha Selim, Dec 2026.
"""
function sinc_dvr_grid(mode::VibMode, n::Int)
    # Author: Taha Selim, Dec 2026
    a = 1 / sqrt(reduced_mass(mode) * harmonic_frequency(mode))
    dq = sqrt(2pi / n) * a
    return dq .* ((0:n-1) .- (n - 1) / 2)
end

"""
    DVRHamiltonian

Sinc-DVR Hamiltonian of one rotational level `j`: fields `mode`, `potential`,
`n_qubits`, `j`, `grid`, `dq`. Build it with [`dvr_hamiltonian`](@ref).

Author: Taha Selim, Dec 2026.
"""
struct DVRHamiltonian{P}
    mode::VibMode
    potential::P
    n_qubits::Int
    j::Int
    grid::Vector{Float64}
    dq::Float64
end

"""
    dvr_hamiltonian(mode; potential=HarmonicPotential(mode.k_harm), n_qubits=4, j=0, grid=nothing)

Set up the sinc-DVR Hamiltonian on `2^n_qubits` grid points.

Author: Taha Selim, Dec 2026.
"""
function dvr_hamiltonian(mode::VibMode; potential=HarmonicPotential(mode.k_harm),
                         n_qubits::Int=4, j::Int=0, grid=nothing)
    # Author: Taha Selim, Dec 2026
    g = grid === nothing ? collect(sinc_dvr_grid(mode, 2^n_qubits)) : Float64.(collect(grid))
    length(g) == 2^n_qubits || error("dvr_hamiltonian: the grid must have 2^n_qubits points")
    return DVRHamiltonian(mode, potential, n_qubits, j, g, g[2] - g[1])
end

"""
    dvr_matrix(ham; unit=:hartree) -> Matrix

Matrix of the Hamiltonian in the DVR basis (`unit = :hartree` or `:cm1`).

Author: Taha Selim, Dec 2026.
"""
function dvr_matrix(ham::DVRHamiltonian; unit::Symbol=:hartree)
    # Author: Taha Selim, Dec 2026
    H = sinc_dvr_kinetic(length(ham.grid), ham.dq, reduced_mass(ham.mode))
    jj = ham.j * (ham.j + 1)
    for (i, Q) in enumerate(ham.grid)
        H[i, i] += ham.potential(Q) + jj / (2 * moment_of_inertia(ham.mode, Q))
    end
    return unit == :cm1 ? H .* au2cm1 : H
end

"""
    dvr_fix_signs(V) -> Matrix

Phase convention of real eigenvectors (columns): the outermost significant lobe
at positive `Q` is positive.

Author: Taha Selim, Dec 2026.
"""
function dvr_fix_signs(V::AbstractVecOrMat)
    # Author: Taha Selim, Dec 2026
    W = Matrix{Float64}(reshape(V, size(V, 1), :))
    for k in axes(W, 2)
        col = view(W, :, k)
        big = findlast(>(0.1 * maximum(abs, col)), abs.(col))
        col[big] < 0 && (col .*= -1)
    end
    return W
end

"""
    dvr_solve(ham; unit=:cm1) -> (energies, vectors)

Classical reference: exact diagonalisation of the DVR Hamiltonian. The columns
of `vectors` are the DVR amplitudes of the eigenstates.

Author: Taha Selim, Dec 2026.
"""
function dvr_solve(ham::DVRHamiltonian; unit::Symbol=:cm1)
    # Author: Taha Selim, Dec 2026
    F = eigen(Symmetric(dvr_matrix(ham; unit=unit)))
    return F.values, dvr_fix_signs(F.vectors)
end

"""
    dvr_wavefunction(ham, amplitudes)

DVR amplitudes -> wave function values `chi(Q_i)`, normalised as `Σ |chi|² dQ = 1`.

Author: Taha Selim, Dec 2026.
"""
dvr_wavefunction(ham::DVRHamiltonian, amplitudes) = amplitudes ./ sqrt(ham.dq)

"""
    dvr_transition_matrix(ham, vectors) -> Matrix

Matrix elements `<v|Q|v'>` between states given by the columns of `vectors`
(`Q` is diagonal in the DVR).

Author: Taha Selim, Dec 2026.
"""
dvr_transition_matrix(ham::DVRHamiltonian, vectors::AbstractMatrix) =
    vectors' * (ham.grid .* vectors)

end # module
