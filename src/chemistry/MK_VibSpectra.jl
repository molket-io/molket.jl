module MK_VibSpectra
# Docs
# © MolKet 2026, MIT License
# www.molket.io
# Vibrational spectra of anharmonic oscillators, built on the MolKet chemistry
# library (MK_bosonicOp, MK_Hqladder, MK_Heig, HO_WFs) with the same logic:
#   H = ω (a†a + 1/2) + g1 Q + t111 Q^3 + u1111 Q^4      (dimensionless Q)
# diagonalised in the harmonic-oscillator basis, transition frequencies and
# infrared (IR) intensities, broadened spectra, and the mapping of the
# vibrational Hamiltonian to qubits (binary/compact and unary/one-hot encodings).
# ==================================================================
# Author: Taha Selim, Nov 2026
# Maintained by: Taha Selim
# Builds on: Taha Selim and Alain Chancé, CO2 symmetric-stretch tutorial
#            (examples/Hvib_MLdemo.ipynb, January 2025).
# ==================================================================

using LinearAlgebra
using Printf

using ..constants: cm1, Ang, amu
using ..MK_Hqladder: Qcan_p1, Qcan_pn, H_harm
using ..MK_Heig: Heig
using ..MK_Pauli: pauli_decompose, PauliTerm

export vib_constants_qcan, H_vib1D, vib_levels, print_vib_levels,
       vib_basis_convergence, ir_transitions, print_ir_transitions,
       broaden_spectrum, qubit_hamiltonian, transition_lines, vib_state_index, unary_states,
       boltzmann_populations

"""
    vib_constants_qcan(; h, g1=0.0, t111=0.0, u1111=0.0, mu=1.0) -> NamedTuple

Convert the derivatives of a 1D potential with respect to the **mass-weighted**
normal coordinate `Q` (units `Eh Å^-k u^-k/2`, as published in the literature,
e.g. `h = ∂²V/∂Q²`, `g1 = ∂V/∂Q`, `t111 = ∂³V/∂Q³`, `u1111 = ∂⁴V/∂Q⁴`) to the
coefficients of the Hamiltonian in the dimensionless coordinate `q`:

    H = ω (p² + q²)/2 + g q + t q³ + u q⁴,
    ω = sqrt(h),  g = g1/√ω,  t = t111/(6 ω^{3/2}),  u = u1111/(24 ω²)   (all in Eh)

Returns `(omega, g, t, u)` in hartree.

Author: Taha Selim, Nov 2026 (conversion of the CO2 tutorial of T. Selim & A. Chancé).
"""
function vib_constants_qcan(; h::Real, g1::Real=0.0, t111::Real=0.0, u1111::Real=0.0,
                            mu::Real=1.0)
    # Author: Taha Selim, Nov 2026
    unit = 1/(Ang*sqrt(amu))           # Å^-1 u^-1/2  ->  bohr^-1 me^-1/2
    omega = sqrt(h*unit^2/mu)
    s = sqrt(mu*omega)
    g = g1*unit/s
    t = (1/6)*t111*unit^3/s^3
    u = (1/24)*u1111*unit^4/s^4
    return (omega = omega, g = g, t = t, u = u)
end

"""
    H_vib1D(N; omega, g=0.0, t=0.0, u=0.0) -> Matrix{Float64}

Anharmonic 1D vibrational Hamiltonian (hartree) in the first `N` harmonic
oscillator states:  `ω(a†a + 1/2) + g Q + t Q³ + u Q⁴`.
All the powers of `Q` are exact (see `Qcan_pn`).

Author: Taha Selim, Nov 2026.
"""
function H_vib1D(N::Int; omega::Real, g::Real=0.0, t::Real=0.0, u::Real=0.0)
    # Author: Taha Selim, Nov 2026
    H = H_harm(N; omega=omega) + g*Qcan_p1(N) + t*Qcan_pn(N, 3) + u*Qcan_pn(N, 4)
    H = real.(H)
    return Matrix(Symmetric((H + H')/2))
end

"""
    vib_levels(H; nlevels=size(H,1)) -> NamedTuple

Eigen-analysis of a vibrational Hamiltonian: `E` (Eh), `V` (eigenvectors),
`zpe_cm1` (zero-point energy), `levels_cm1` (`E_n - E_0`).

Author: Taha Selim, Nov 2026.
"""
function vib_levels(H::AbstractMatrix; nlevels::Int=size(H,1))
    # Author: Taha Selim, Nov 2026
    E, V = Heig(H)
    nl = min(nlevels, length(E))
    return (E = E[1:nl], V = V[:, 1:nl], zpe_cm1 = E[1]/cm1,
            levels_cm1 = (E[1:nl] .- E[1]) ./ cm1)
end

"""
    print_vib_levels(levels; reference=nothing)

Table of the vibrational levels (cm⁻¹); optional `reference` values (e.g.
experiment) are printed with the deviation.

Author: Taha Selim, Nov 2026.
"""
function print_vib_levels(lv; reference=nothing)
    # Author: Taha Selim, Nov 2026
    @printf("ZPE = %.3f cm^-1\n", lv.zpe_cm1)
    println("  n      E_n - E_0 [cm^-1]", reference === nothing ? "" : "    reference    deviation")
    for (k, e) in enumerate(lv.levels_cm1)
        if reference !== nothing && k <= length(reference) && reference[k] !== nothing
            @printf("%3d   %18.3f   %10.3f   %10.3f\n", k-1, e, reference[k], e - reference[k])
        else
            @printf("%3d   %18.3f\n", k-1, e)
        end
    end
end

"""
    vib_basis_convergence(Ns; omega, g=0, t=0, u=0, nlevels=4) -> Matrix

Levels `E_n - E_0` (cm⁻¹, columns `n = 0..nlevels-1`, plus the ZPE in the first
column) for each basis size in `Ns`.

Author: Taha Selim, Nov 2026.
"""
function vib_basis_convergence(Ns; omega, g=0.0, t=0.0, u=0.0, nlevels::Int=4)
    # Author: Taha Selim, Nov 2026
    tab = zeros(length(Ns), nlevels + 1)
    for (i, N) in enumerate(Ns)
        lv = vib_levels(H_vib1D(N; omega=omega, g=g, t=t, u=u); nlevels=min(nlevels, N))
        tab[i, 1] = lv.zpe_cm1
        tab[i, 2:length(lv.levels_cm1)+1] = lv.levels_cm1
    end
    return tab
end

"""
    boltzmann_populations(E, T) -> Vector

Boltzmann populations of the levels `E` (Eh) at the temperature `T` (K).
`T = 0` puts all the population in the ground state.

Author: Taha Selim, Nov 2026.
"""
function boltzmann_populations(E::AbstractVector, T::Real)
    # Author: Taha Selim, Nov 2026
    T <= 0 && return [i == 1 ? 1.0 : 0.0 for i in eachindex(E)]
    kT = 3.166811563e-6 * T          # Boltzmann constant in Eh/K
    w = exp.(-(E .- E[1]) ./ kT)
    return w ./ sum(w)
end

"""
    ir_transitions(E, V; dipole=Qcan_p1(size(V,1)), T=0.0, nlevels=size(V,2),
                   weight=:ir, threshold=1e-8)

Stick spectrum: for every pair `i < f` among the first `nlevels` states, the
transition wavenumber `ν = (E_f - E_i)/cm1` and the relative intensity

* `weight = :ir`    : `I ∝ ν (p_i - p_f) |<f|μ|i>|²`  (IR absorption, `μ` = dipole);
* `weight = :raman` : `I ∝ (p_i - p_f) |<f|α|i>|²`    (Raman, `α` = polarizability;
  the laser-frequency factor is omitted),

where `p` are Boltzmann populations at `T` (K) and the transition operator
(`dipole` keyword) is a matrix in the HO basis — by default linear in `Q`
(`μ ∝ Q` or `α ∝ Q`). Intensities are normalised to the strongest line.

Author: Taha Selim, Nov 2026.
"""
function ir_transitions(E::AbstractVector, V::AbstractMatrix;
                        dipole::AbstractMatrix=Qcan_p1(size(V,1)), T::Real=0.0,
                        nlevels::Int=size(V,2), threshold::Real=1e-8,
                        weight::Symbol=:ir)
    # Author: Taha Selim, Nov 2026
    weight in (:ir, :raman) || error("weight must be :ir or :raman")
    nl = min(nlevels, size(V,2))
    p = boltzmann_populations(E[1:nl], T)
    lines = NamedTuple{(:i, :f, :nu_cm1, :tdm2, :intensity),
                       Tuple{Int,Int,Float64,Float64,Float64}}[]
    for i in 1:nl, f in i+1:nl
        tdm = dot(V[:, f], dipole * V[:, i])
        nu = (E[f] - E[i]) / cm1
        I = (weight == :ir ? nu : 1.0) * (p[i] - p[f]) * abs2(tdm)
        I > 0 && push!(lines, (i = i-1, f = f-1, nu_cm1 = nu, tdm2 = abs2(tdm), intensity = I))
    end
    isempty(lines) && return lines
    Imax = maximum(l.intensity for l in lines)
    lines = [(i = l.i, f = l.f, nu_cm1 = l.nu_cm1, tdm2 = l.tdm2,
              intensity = l.intensity / Imax) for l in lines if l.intensity / Imax > threshold]
    return sort(lines, by = l -> l.nu_cm1)
end

"""
    transition_lines(E, V; kwargs...)

Alias of [`ir_transitions`](@ref) (use `weight=:raman` for Raman spectra).

Author: Taha Selim, Nov 2026.
"""
transition_lines(E, V; kwargs...) = ir_transitions(E, V; kwargs...)

"""
    print_ir_transitions(lines; min_intensity=0.0)

Table of the IR stick spectrum returned by [`ir_transitions`](@ref).

Author: Taha Selim, Nov 2026.
"""
function print_ir_transitions(lines; min_intensity::Real=0.0)
    # Author: Taha Selim, Nov 2026
    println(" i -> f     nu [cm^-1]     |<f|O|i>|^2     rel. intensity")
    for l in lines
        l.intensity < min_intensity && continue
        @printf("%2d -> %-2d  %12.3f   %14.6e   %14.6e\n", l.i, l.f, l.nu_cm1, l.tdm2, l.intensity)
    end
end

"""
    broaden_spectrum(nu, intensity; grid, fwhm=10.0, shape=:lorentzian) -> Vector

Convolute a stick spectrum with Lorentzian (`:lorentzian`) or Gaussian
(`:gaussian`) line shapes of full width at half maximum `fwhm` (cm⁻¹).
Each line keeps its peak height.

Author: Taha Selim, Nov 2026.
"""
function broaden_spectrum(nu::AbstractVector, intensity::AbstractVector;
                          grid::AbstractVector, fwhm::Real=10.0, shape::Symbol=:lorentzian)
    # Author: Taha Selim, Nov 2026
    S = zeros(length(grid))
    γ = fwhm/2
    σ = fwhm/(2*sqrt(2*log(2)))
    for (ν0, I0) in zip(nu, intensity)
        if shape == :lorentzian
            S .+= I0 .* γ^2 ./ ((grid .- ν0).^2 .+ γ^2)
        elseif shape == :gaussian
            S .+= I0 .* exp.(-(grid .- ν0).^2 ./ (2σ^2))
        else
            error("Unknown line shape $shape (use :lorentzian or :gaussian)")
        end
    end
    return S
end
broaden_spectrum(lines::AbstractVector{<:NamedTuple}; kwargs...) =
    broaden_spectrum([l.nu_cm1 for l in lines], [l.intensity for l in lines]; kwargs...)

"""
    vib_state_index(n, nq; encoding=:binary) -> Int

Index (0-based) of the computational basis state that encodes the vibrational
state `|n>` on `nq` qubits:
* `:binary` (compact) : `|n> -> |bin(n)>`, needs `2^nq >= N`;
* `:unary`  (one-hot) : `|n> -> |0..1_n..0>` (qubit `n` set), needs `nq >= N`.
The returned index is the position in the state vector of a **big-endian**
register (character `k` of the label = qubit `k-1`).

Author: Taha Selim, Nov 2026.
"""
function vib_state_index(n::Int, nq::Int; encoding::Symbol=:binary)
    # Author: Taha Selim, Nov 2026
    if encoding == :binary
        n < 2^nq || error("n = $n cannot be encoded on $nq qubits")
        return n
    elseif encoding == :unary
        n < nq || error("n = $n cannot be encoded on $nq qubits (unary)")
        return 1 << (nq - 1 - n)   # qubit n set, big-endian
    else
        error("Unknown encoding $encoding (use :binary or :unary)")
    end
end

"""
    unary_states(N) -> Vector{Int}

State-vector indices (0-based, big-endian) of the `N` one-hot states.

Author: Taha Selim, Nov 2026.
"""
unary_states(N::Int) = [vib_state_index(n, N; encoding=:unary) for n in 0:N-1]

"""
    qubit_hamiltonian(H; encoding=:binary, penalty=nothing) -> (Hq, terms, nq)

Map the `N × N` vibrational Hamiltonian `H` to a qubit Hamiltonian.

* `:binary` — `nq = ceil(log2 N)` qubits. If `N < 2^nq` the unused states get
  the diagonal energy `penalty` (default: `max(diag(H)) + 10·ω-scale`) so that
  they cannot appear among the low-lying levels.
* `:unary`  — `nq = N` qubits, `Hq = Σ_ij H_ij |e_i><e_j|` on the one-hot states
  (the other states are given the `penalty` energy).

Returns the `2^nq × 2^nq` matrix (big-endian ordering), its Pauli decomposition
(`Vector{PauliTerm}`, big-endian labels: character `k` acts on qubit `k-1`)
and `nq`.

Author: Taha Selim, Nov 2026 (encodings as described in the CO2 tutorial).
"""
function qubit_hamiltonian(H::AbstractMatrix; encoding::Symbol=:binary, penalty=nothing,
                           tol::Real=1e-12)
    # Author: Taha Selim, Nov 2026
    N = size(H, 1)
    Hr = Matrix(H)
    scale = maximum(abs.(diag(Hr)))
    pen = penalty === nothing ? maximum(real.(diag(Hr))) + 10*scale : penalty
    if encoding == :binary
        nq = max(1, ceil(Int, log2(N)))
        d = 2^nq
        Hq = zeros(eltype(Hr), d, d)
        Hq[1:N, 1:N] = Hr
        for k in N+1:d
            Hq[k, k] = pen
        end
    elseif encoding == :unary
        nq = N
        d = 2^nq
        idx = unary_states(N) .+ 1
        Hq = zeros(eltype(Hr), d, d)
        for k in 1:d
            Hq[k, k] = pen
        end
        Hq[idx, idx] = Hr
    else
        error("Unknown encoding $encoding (use :binary or :unary)")
    end
    terms = pauli_decompose(Hq; tol=tol)
    return Hq, terms, nq
end

end # module MK_VibSpectra
