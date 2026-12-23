# Chemistry library

All energies are in hartree (atomic units, ħ = mₑ = 1); `E / cm1` converts to cm⁻¹.

## Harmonic-oscillator basis

| function | |
|---|---|
| `a_Op(N)`, `adag_Op(N)`, `n_Op(N)`, `q_Op(N)`, `p_Op(N)` | ladder, number, position and momentum operators in `N` HO states |
| `Qcan_p1(N)` … `Qcan_p4(N)`, `Qcan_pn(N, k)` | powers of the dimensionless normal coordinate `Q = (a + a†)/√2` (exact matrix elements) |
| `Pcan_p2(N)` | `P²` |
| `H_harm(N; omega)` | `ω(a†a + ½)` |
| `Heig(H)` | sorted eigenvalues/eigenvectors (Hermitian solver) |
| `H_ho1D(H, qnum, Qgrid)` | eigenpairs and eigenfunctions on a grid |
| `HO_wfs1D(n, x)`, `HO_wfs1De(n, x)` | normalised HO functions ψ₀…ψₙ (without the Gaussian for quadratures) |
| `prob_hoWFs(nquad)` | orthonormality check with Gauss–Hermite quadrature |
| `Hprint_fast`, `Evalues_print`, `Evec_print` | printing helpers |
| `Q_canonical`, `Q_cartesian` | coordinate conversions |

## Special functions

`ghermite`, `gchebhermite`, `glaguerre`, `laguerre`; `gauss_hermite_quadratures`,
`gauss_laguerre_quadratures`; `Ylm`, `Clm`, `Slm`, `Rlm`; `psi_2Dhydrogen`, `psi_3Dhydrogen`.

## He–CO₂(ν₂) potential

```julia
heco2pot(R, Q, θ, φ; unit=:cm1)        # R in bohr, angles in radians
heco2pot_grid1D(var="R", lower=4.5, upper=12.0, step=0.05, theta=90.0)   # cuts (degrees)
```

The Fortran surface (T. Selim, A. van der Avoird, G. C. Groenenboom, J. Chem. Phys. 2023) is
compiled for the current platform on first use (`build_heco2pot`, needs `gfortran`).
