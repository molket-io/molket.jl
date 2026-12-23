module constants
# Docs
# Constants and units used in the code and the whole package are defined here.
# © MolKet 2024, MIT License — www.molket.io
# ==================================================================
# Author: Taha Selim
# Updated and maintained by: Taha Selim, Nov 2026
#   - added the conversion factors eV and Kelvin used by the spectra module.
# ==================================================================

export au2cm1, NA, h_const, cm1, Ang, amu, au2eV, au2K

const cm1::Float64 = 1/219474.63137098 # atomic units to cm^-1 conversion factor
                            # calcualted as 1/cm1 gives the value as 1/cm1
                            # i.e. E[cm^-1] = E[Eh] / cm1, and E[Eh] = E[cm^-1] * cm1
const au2cm1::Float64 = 1/cm1 # atomic units to cm^-1 conversion factor
const NA::Float64 = 6.02214199e23 # Avogadro's number, copied from NIST
const h_const::Float64 = 6.6260693e-34 # Planck's constant, J.s
const Ang::Float64    = 1/0.5291772083 # 1 Angstrom in bohr
const amu::Float64    = 1/5.485799110e-4 # 1 atomic mass unit (Dalton) in electron masses
const au2eV::Float64  = 27.211386245988 # Hartree to eV (CODATA 2018)
const au2K::Float64   = 315775.02480407 # Hartree to Kelvin (CODATA 2018)

end # module
