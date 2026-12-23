# CO2 symmetric-stretch vibrational levels and wave functions with VQE/VQD in MolKet.jl
# © MolKet 2026, MIT License — www.molket.io
# Author: Taha Selim, Dec 2026
#
# Monomer Hamiltonian and sinc-DVR of the MC-DWBA paper (Selim, Christianen,
# van der Avoird, Groenenboom, J. Chem. Phys. 155, 034105 (2021)), mapped to
# qubits and solved with VQE (v = 0) and VQD (v = 1, 2, ...).
#
# Run from the root of molket.jl:
#
#   julia --project=projects/co2_vib_spectra projects/co2_vib_spectra/run_co2_nu1.jl
#   ... run_co2_nu1.jl --backend shots                   # MolKet sampler (shot noise only)
#   ... run_co2_nu1.jl --backend noisy                   # noisy simulation of an IBM device (Qiskit bridge)
#   ... run_co2_nu1.jl --backend ibm                     # real IBM Quantum hardware (Qiskit bridge)
#   ... run_co2_nu1.jl --backend shots --mode optimize   # VQD loop on the backend
#   ... run_co2_nu1.jl --potential-file data/co2_q1_ccsdt.dat
#
# Options: --n-qubits 4  --n-states 3  --j 0,2,4  --reps 3  --beta 1e4
#          --shots 4096  --backend-name FakeSherbrooke|ibm_xxx  --maxiter 150
#          --optimizer spsa|nelder_mead  --cold-start  --seed 1  --outdir DIR
#          --potential-unit hartree|cm1  --no-plots

using LinearAlgebra
using Printf
using Random
using JSON3
using MolKet

const HERE = @__DIR__
const NO_PLOTS = "--no-plots" in ARGS
NO_PLOTS || include(joinpath(HERE, "co2_plots.jl"))     # loads Plots.jl

# ----------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------
function parse_args(args)
    o = Dict{String,Any}("n-qubits" => 4, "n-states" => 3, "j" => "0", "reps" => 3,
                         "beta" => 1.0e4, "backend" => "statevector", "backend-name" => "",
                         "mode" => "evaluate", "optimizer" => "spsa", "maxiter" => 150,
                         "shots" => 4096, "seed" => 1, "outdir" => joinpath(HERE, "results"),
                         "potential-file" => "", "potential-unit" => "hartree",
                         "cold-start" => false, "no-plots" => false)
    i = 1
    while i <= length(args)
        key = replace(args[i], r"^--" => "")
        haskey(o, key) || error("unknown option --$key (see the header of run_co2_nu1.jl)")
        if o[key] isa Bool
            o[key] = true; i += 1
        else
            v = args[i+1]
            o[key] = o[key] isa Int ? parse(Int, v) : o[key] isa Float64 ? parse(Float64, v) : v
            i += 2
        end
    end
    o["backend"] in ("statevector", "shots", "noisy", "ibm") ||
        error("--backend must be statevector, shots, noisy or ibm")
    o["mode"] in ("evaluate", "optimize") || error("--mode must be evaluate or optimize")
    return o
end

# ----------------------------------------------------------------------------
# backends: a function  circuits -> counts  is all that is needed
# ----------------------------------------------------------------------------
"Returns (run_counts, description, job_ids); `run_counts(circuits)` gives one counts Dict per circuit."
function make_backend(o)
    shots = o["shots"]; job_ids = String[]
    if o["backend"] == "shots"
        rng = MersenneTwister(o["seed"] + 6)
        return (circs -> [sample_counts(c, shots; rng=rng) for c in circs]),
               "MolKet sampler, noise free ($shots shots)", job_ids
    end
    name = o["backend-name"]
    spec = o["backend"] == "noisy" ? "fake:" * (isempty(name) ? "FakeSherbrooke" : name) :
                                     "ibm:" * (isempty(name) ? "least_busy" : name)
    function run_counts(circs)
        r = run_qiskit(circs; mode="counts", backend=spec, shots=shots, seed=o["seed"] + 6,
                       optimization_level=3)
        r.job_id === nothing || push!(job_ids, r.job_id)
        return r.counts
    end
    desc = o["backend"] == "noisy" ? "noisy Qiskit Aer simulation of $(spec[6:end]) ($shots shots)" :
                                     "IBM Quantum $(spec[5:end]) ($shots shots)"
    return run_counts, desc, job_ids
end

"Statistical error of an energy from counts: sqrt(Σ c_P² (1 - <P>²) / shots) (covariances neglected)."
function energy_error(terms, vals, shots)
    s = 0.0
    for t in terms
        all(==('I'), t.label) && continue
        s += real(t.coeff)^2 * (1 - vals[t.label]^2) / shots
    end
    return sqrt(s)
end

"Grid probabilities from Z-basis counts: the label of grid point i is the binary form of i-1."
function counts_to_probabilities(counts, nq)
    p = zeros(2^nq)
    for (bits, c) in counts
        p[parse(Int, bits; base=2) + 1] += c
    end
    return p ./ sum(p)
end

# ----------------------------------------------------------------------------
# output
# ----------------------------------------------------------------------------
function levels_table(j, Eex, Eid, Em, dEm, desc)
    io = IOBuffer(); n = length(Eid)
    println(io, "CO2 symmetric stretch, j = $j   (energies in cm^-1)\n")
    head = @sprintf("%2s %12s %12s %9s", "v", "E sinc-DVR", "E VQE ideal", "diff")
    Em === nothing || (head *= @sprintf(" %12s %8s %10s", "E measured", "+/-", "diff"))
    println(io, head); println(io, "-"^length(head))
    for v in 1:n
        row = @sprintf("%2d %12.3f %12.3f %9.4f", v - 1, Eex[v], Eid[v], Eid[v] - Eex[v])
        Em === nothing || (row *= @sprintf(" %12.2f %8.2f %10.2f", Em[v], dEm[v], Em[v] - Eex[v]))
        println(io, row)
    end
    println(io, "\nTransition frequencies v=0 -> v (cm^-1)")
    head = @sprintf("%2s %12s %12s", "v", "sinc-DVR", "VQE ideal")
    Em === nothing || (head *= @sprintf(" %12s %8s", "measured", "+/-"))
    println(io, head); println(io, "-"^length(head))
    for v in 2:n
        row = @sprintf("%2d %12.3f %12.3f", v - 1, Eex[v] - Eex[1], Eid[v] - Eid[1])
        Em === nothing || (row *= @sprintf(" %12.2f %8.2f", Em[v] - Em[1], hypot(dEm[v], dEm[1])))
        println(io, row)
    end
    Em === nothing || println(io, "\n'measured' = energies evaluated on: $desc")
    println(io, "\nPaper (nu1): harmonic CCSD(T) 1346.1 cm^-1, experiment 1333.0 cm^-1")
    return String(take!(io))
end

function matrix_string(M)
    io = IOBuffer()
    for r in axes(M, 1)
        println(io, " ", join((@sprintf("%9.5f", abs(x) < 5e-6 ? 0.0 : x) for x in M[r, :]), " "))
    end
    return String(take!(io))
end

# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
function main(args)
    o = parse_args(args)
    nq, n, reps, beta = o["n-qubits"], o["n-states"], o["reps"], o["beta"]
    mode = co2_mode(:nu1)
    potential = isempty(o["potential-file"]) ? HarmonicPotential(mode.k_harm) :
                read_potential(o["potential-file"]; energy_unit=Symbol(o["potential-unit"]))
    potname = potential isa HarmonicPotential ? "harmonic" : "tabulated"
    tag = o["backend"] == "statevector" ? "statevector" : o["backend"] * "_" * o["mode"]
    outdir = joinpath(o["outdir"], tag); mkpath(outdir)
    println("CO2 nu1 | $potential | $nq qubits ($(2^nq) DVR points) | backend: $(o["backend"])")

    for j in parse.(Int, split(string(o["j"]), ","))
        t0 = time()
        ham = dvr_hamiltonian(mode; potential=potential, n_qubits=nq, j=j)
        Eex, Vex = dvr_solve(ham; unit=:cm1)
        terms = pauli_decompose(dvr_matrix(ham; unit=:cm1); tol=1e-8)
        np = n_params_ry_cx(nq, reps)
        println("\n=== j = $j ===")
        @printf("grid: Q in [%.3f, %.3f], dQ = %.4f\n", ham.grid[1], ham.grid[end], ham.dq)
        println("qubit Hamiltonian: $(length(terms)) Pauli terms in $(length(qwc_groups(terms))) ",
                "measurement groups; ansatz: $np parameters, $(reps*(nq-1)) CX gates")

        # 1) ideal VQE / VQD with the MolKet state-vector simulator
        println("ideal VQE/VQD (MolKet statevector, L-BFGS + parameter-shift gradients):")
        ideal = vqd(terms, nq, n; reps=reps, beta=beta, restarts=6, optimizer=:lbfgs, seed=o["seed"])
        thetas = ideal.thetas; histories = ideal.histories
        for v in 1:n
            @printf("  v=%d: E = %12.4f   (%d iterations)\n", v - 1, ideal.energies[v], length(histories[v]))
        end

        # 2) sampled backend: MolKet sampler, noisy Qiskit simulator or IBM hardware
        Em = dEm = probs = nothing
        desc = "MolKet statevector simulator"; job_ids = String[]
        if o["backend"] != "statevector"
            run_counts, desc, job_ids = make_backend(o)
            println("backend: $desc")
            ansatz(θ) = ry_cx_ansatz(nq, θ; reps=reps)
            if o["mode"] == "optimize"
                println("VQE/VQD loop on the backend ($(o["optimizer"])):")
                function energy(θ)
                    circs, groups = measurement_circuits(ansatz(θ), terms)
                    return energy_from_counts(run_counts(circs), groups)[1]
                end
                overlap(θ, θr) = overlap_from_counts(
                    run_counts([ry_cx_overlap_circuit(nq, θ, θr; reps=reps)])[1])
                res = vqd_custom(energy, overlap, np, n; beta=beta, optimizer=Symbol(o["optimizer"]),
                                 maxiter=o["maxiter"], seed=o["seed"], verbose=true,
                                 initial_thetas=o["cold-start"] ? nothing : thetas)
                thetas = res.thetas; histories = res.histories
            end
            println("measuring energies and wave functions on the backend ...")
            # one batch: for every state the measurement-group circuits + one Z-basis circuit
            _, groups = measurement_circuits(ansatz(thetas[1]), terms)
            batch = Any[]
            for θ in thetas
                append!(batch, measurement_circuits(ansatz(θ), terms)[1])
                push!(batch, ansatz(θ))
            end
            counts = run_counts(batch)
            ng = length(groups)
            Em = zeros(n); dEm = zeros(n); probs = Vector{Vector{Float64}}()
            for v in 1:n
                c = counts[(v-1)*(ng+1)+1 : v*(ng+1)]
                Em[v], vals = energy_from_counts(c[1:ng], groups)
                dEm[v] = energy_error(terms, vals, o["shots"])
                push!(probs, counts_to_probabilities(c[end], nq))
            end
        end

        # 3) wave functions of the optimised circuits (ideal state of each circuit)
        Hcm = dvr_matrix(ham; unit=:cm1)
        Vqc = hcat([ry_cx_state(nq, θ; reps=reps) for θ in thetas]...)
        for v in 1:n
            dot(Vqc[:, v], Vex[:, v]) < 0 && (Vqc[:, v] .*= -1)   # sign convention of the reference
        end
        Eid = [dot(Vqc[:, v], Hcm, Vqc[:, v]) for v in 1:n]
        overlaps = [abs(dot(Vqc[:, v], Vex[:, v])) for v in 1:n]

        # 4) output
        text = levels_table(j, Eex, Eid, Em, dEm, desc) *
               "\nOverlap |<chi_v(VQE)|chi_v(DVR)>|: " * join((@sprintf("%.6f", x) for x in overlaps), "  ") *
               "\n\nTransition matrix elements <v|Q|v'> (VQE circuits):\n" *
               matrix_string(dvr_transition_matrix(ham, Vqc)) *
               "sinc-DVR:\n" * matrix_string(dvr_transition_matrix(ham, Vex[:, 1:n]))
        println("\n", text)
        write(joinpath(outdir, "levels_j$j.txt"), text)
        open(joinpath(outdir, "results_j$j.json"), "w") do io
            JSON3.pretty(io, Dict(
                "j" => j, "potential" => string(potential), "n_qubits" => nq, "backend" => desc,
                "mode" => o["mode"], "grid" => ham.grid, "e_exact_cm" => Eex[1:n],
                "e_vqe_ideal_cm" => Eid, "e_measured_cm" => Em, "e_measured_err_cm" => dEm,
                "thetas" => thetas,
                "wavefunctions_vqe" => [dvr_wavefunction(ham, Vqc[:, v]) for v in 1:n],
                "wavefunctions_exact" => [dvr_wavefunction(ham, Vex[:, v]) for v in 1:n],
                "probabilities_measured" => probs, "job_ids" => job_ids,
                "harmonic_frequency_cm" => harmonic_frequency(mode) * au2cm1))
        end
        if !NO_PLOTS
            title = "CO2 nu1, j=$j, $potname potential, $nq qubits"
            plot_wavefunctions(joinpath(outdir, "wavefunctions_j$j.png"), ham, Eex, Vex, Eid, Vqc,
                               probs; title=title, backend=desc)
            plot_spectrum(joinpath(outdir, "spectrum_j$j.png"), Eex, Eid, Em, dEm;
                          title=title, backend=desc)
            plot_convergence(joinpath(outdir, "convergence_j$j.png"), histories, Eex; title=title)
        end
        @printf("\nsaved to %s/  (%.0f s)\n", outdir, time() - t0)
    end
end

abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS)
