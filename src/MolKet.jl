"""
    MolKet

MolKet.jl — quantum circuit simulation and quantum algorithms for chemistry.

* quantum circuits / state-vector simulator: `qc_init`, `op`, `q` (gates),
  `show_statevector`, measurements and samplers;
* tensor library `QTensor` (sparse, big- and little-endian);
* chemistry library: bosonic operators, harmonic-oscillator basis, normal
  coordinates, vibrational Hamiltonians and spectra (`MK_VibSpectra`), special
  polynomials, quadratures, spherical harmonics, hydrogen wave functions;
* Pauli algebra (`MK_Pauli`), VQE/VQD (`MK_VQE`), optimisers (`MK_Optimize`);
* sinc-DVR vibrational Hamiltonians and tabulated potentials (`MK_SincDVR`);
* Qiskit / IBM Quantum bridge (`MK_Qiskit`): run MolKet circuits on Qiskit
  simulators or IBM hardware and bring the results back to Julia.

© MolKet 2023-2026, MIT License — www.molket.io
Authors: Taha Selim and Alain Chancé. Updated and maintained by: Taha Selim.
"""
module MolKet
# ==================================================================
# © MolKet 2024, MIT License.
# Authors: Taha Selim and Alain Chancé.
# Updated and maintained by: Taha Selim, Nov 2026
#   The package is now a standard Julia package (Project.toml, src/, test/,
#   ext/). Every sub-module is included exactly ONCE here, in dependency order;
#   before, each file re-included its dependencies, which created several
#   incompatible copies of the same modules (e.g. three `quantum_gates`) and
#   printed the "Load ..." messages many times.
# ==================================================================

using LinearAlgebra
using SparseArrays
using SpecialFunctions
using Libdl

"Version of MolKet.jl."
const MOLKET_VERSION = v"0.3.0"
"Root folder of the MolKet.jl repository (data in `lib_potential`, Qiskit runner in `python`)."
const MOLKET_ROOT = normpath(joinpath(@__DIR__, ".."))

# --- core: conventions, constants, utilities -------------------------------
include("conventions.jl")
include("constants.jl")
include("custom_functions.jl")
# --- quantum computing ------------------------------------------------------
include("quantum_gates.jl")
include("QTensor.jl")
include("quantum_circuit.jl")
include("measurements.jl")
include("MK_Pauli.jl")
include("MK_Optimize.jl")
include("MK_VQE.jl")
# --- chemistry library ------------------------------------------------------
include("chemistry/MK_SpecialPolynomials.jl")
include("chemistry/MK_GaussQuadratures.jl")
include("chemistry/MK_bosonicOp.jl")
include("chemistry/MK_HamiltonianPrint.jl")
include("chemistry/HO_wfs.jl")
include("chemistry/MK_Heig.jl")
include("chemistry/MK_Hqladder.jl")
include("chemistry/MK_Hcoordinates.jl")
include("chemistry/MK_SphericalHarmonics.jl")
include("chemistry/hydrogen3D.jl")
include("chemistry/MK_VibSpectra.jl")
include("chemistry/MK_SincDVR.jl")
include("chemistry/MK_HeCO2pot.jl")
# --- I/O and Qiskit bridge ---------------------------------------------------
include("io/MKread_ascii_2Darrays.jl")
include("qiskit/MK_Qiskit.jl")

using .conventions
using .constants
using .custom_functions
using .quantum_gates
using .QTensor
using .quantum_circuit
using .measurements
using .MK_Pauli
using .MK_Optimize
using .MK_VQE
using .MK_SpecialPolynomials
using .MK_GaussQuadratures
using .MK_bosonicOp
using .HamiltonianPrint
using .HO_WFs
using .MK_Heig
using .MK_Hqladder
using .MK_Hcoordinates
using .MK_SphericalHarmonics
using .hydrogen3D
using .MK_VibSpectra
using .MK_SincDVR
using .MK_HeCO2pot
using .MKread_ascii_2Darrays
using .MK_Qiskit

# sub-modules
export conventions, constants, custom_functions, quantum_gates, QTensor,
       quantum_circuit, measurements, MK_Pauli, MK_VQE, MK_SpecialPolynomials,
       MK_GaussQuadratures, MK_bosonicOp, HamiltonianPrint, HO_WFs, MK_Heig,
       MK_Hqladder, MK_Hcoordinates, MK_SphericalHarmonics, hydrogen3D,
       MK_VibSpectra, MK_HeCO2pot, MKread_ascii_2Darrays, MK_Qiskit,
       MK_Optimize, MK_SincDVR
# constants
export cm1, au2cm1, NA, h_const, Ang, amu, au2eV, au2K
# utilities
export MK_sortrows, eye, str2int, str2bin, def_matrix, is_unitary
# gates and tensors
export q, qgate, Rz_gate1, tensor_mul, q_T2D, q_T4D, q_CU_T8D, q_Tctrl, kron_chain
# circuits
export qc_init, init_register, show_statevector, statevector, op, qc_instructions,
       gate_label, print_statevector
# measurements
export z_measure, x_measure, peek_states, measure_state, plot_bas4shots, measure_qubits,
       find_states, sample_counts, probabilities, marginal_counts, counts_table, plot_counts,
       reduced_density_matrix, state_fidelity
# Pauli algebra and VQE
export PauliTerm, pauli_matrix, pauli_decompose, pauli_hamiltonian_matrix,
       pauli_expectation, expectation_value, to_qiskit_label, from_qiskit_label,
       qwc_groups, measurement_basis, expectation_from_counts, energy_from_counts,
       print_pauli_terms
export ry_cx_ansatz, n_params_ry_cx, nelder_mead, vqe, vqd, append_measurement_basis!,
       measurement_circuits, estimate_energy_shots,
       ry_cx_state, parameter_shift_gradient, ry_cx_overlap_circuit, overlap_from_counts,
       vqd_custom, lbfgs, spsa, fd_gradient
# chemistry
export laguerre, glaguerre, ghermite, gchebhermite,
       guass_hermite_quadratures, gauss_hermite_quadratures,
       guass_laguerre_quadratures, gauss_laguerre_quadratures,
       a_Op, adag_Op, n_Op, commutator, a_quOp, adag_quOp, q_Op, p_Op,
       Hprint_fast, Evalues_print, Evec_print, HO_wfs1D, HO_wfs1De,
       Heig, H_ho1D, H_1Dstruct, prob_hoWFs,
       Qcan_p1, Qcan_p2, Qcan_p3, Qcan_p4, Qcan_pn, Pcan_p2, H_harm,
       Q_canonical, Q_cartesian, Ylm, Clm, Slm, Rlm, psi_2Dhydrogen, psi_3Dhydrogen
export vib_constants_qcan, H_vib1D, vib_levels, print_vib_levels, vib_basis_convergence,
       ir_transitions, transition_lines, print_ir_transitions, broaden_spectrum, qubit_hamiltonian,
       vib_state_index, unary_states, boltzmann_populations
export VibMode, co2_mode, reduced_mass, harmonic_frequency, moment_of_inertia,
       CubicSpline, spline_derivative, HarmonicPotential, TabulatedPotential, read_potential,
       sinc_dvr_kinetic, sinc_dvr_grid, DVRHamiltonian, dvr_hamiltonian, dvr_matrix,
       dvr_solve, dvr_wavefunction, dvr_fix_signs, dvr_transition_matrix
export heco2pot, heco2pot_library, build_heco2pot, heco2pot_grid1D
# I/O
export read_ascii_with_strings, read_mixed_data
# Qiskit bridge
export QiskitResult, qiskit_python, qiskit_check, qiskit_payload, to_qasm, run_qiskit,
       qiskit_counts, qiskit_statevector, qiskit_estimate, qiskit_energy_from_counts,
       submit_qiskit, retrieve_qiskit, to_qiskit_order, from_qiskit_order,
       qiskit_to_molket_label, readout_calibration, mitigate_counts
export molket_authors, MOLKET_VERSION, MOLKET_ROOT

"""
    molket_authors()

Print the authors of the package.

Authors: Taha Selim and Alain Chancé. Updated and maintained by: Taha Selim (Nov 2026).
"""
function molket_authors()
    # Use this to print the authors and contributers in the start of the program.
    # Authors: Taha Selim and Alain Chancé
    # Updated and maintained by: Taha Selim, Nov 2026
    println("MolKet.jl v$(MOLKET_VERSION) — © MolKet 2023-2026, MIT License — www.molket.io")
    println("Authors: Taha Selim and Alain Chancé")
    println("Updated and maintained by: Taha Selim")
end

end # module MolKet
