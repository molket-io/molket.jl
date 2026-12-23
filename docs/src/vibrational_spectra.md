# Vibrational spectra

`MK_VibSpectra` builds on the chemistry library with the same logic.

## Hamiltonian

```julia
c = vib_constants_qcan(h=0.24379, g1=-0.0030609, t111=0.30667, u1111=0.31927)
H = H_vib1D(N; omega=c.omega, g=c.g, t=c.t, u=c.u)
```

`H = ω(a†a + ½) + g Q + t Q³ + u Q⁴` in the dimensionless coordinate. `vib_constants_qcan`
converts derivatives with respect to the mass-weighted coordinate (Eh Å⁻ᵏ u⁻ᵏᐟ²) into
`ω = √h`, `g = g₁/√ω`, `t = t₁₁₁/(6ω^{3/2})`, `u = u₁₁₁₁/(24ω²)`.

## Levels and spectra

```julia
lv = vib_levels(H; nlevels=6); print_vib_levels(lv)
tab = vib_basis_convergence([4, 8, 16, 32]; omega=c.omega, g=c.g, t=c.t, u=c.u)
lines = ir_transitions(lv.E, lv.V; dipole=Qcan_p1(N), T=300, weight=:ir)   # or :raman
S = broaden_spectrum(lines; grid=1200:0.5:1400, fwhm=5.0, shape=:lorentzian)
```

## Qubit encodings

```julia
Hq, terms, nq = qubit_hamiltonian(H; encoding=:binary)   # ⌈log₂N⌉ qubits
Hq, terms, nq = qubit_hamiltonian(H; encoding=:unary)    # N qubits (one-hot)
```

`terms` is a `Vector{PauliTerm}` with big-endian labels. Unused computational states get a
penalty energy so that they never appear among the low-lying levels.

## Variational algorithms

```julia
r = vqe(terms, nq; reps=2)            # ground state
d = vqd(terms, nq, 4; reps=2)         # 4 lowest states by deflation
E, _ = estimate_energy_shots(d.circuits[2], terms, 10_000)   # shot-based estimate
```

See `examples/04_vibrational_spectra_CO2.ipynb` for the full workflow including Qiskit and IBM
hardware.
