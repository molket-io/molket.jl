# MolKet.jl test suite
# © MolKet 2026, MIT License — www.molket.io
# Author: Taha Selim, Nov 2026. Maintained by: Taha Selim.
#
# Run with:  julia --project -e 'using Pkg; Pkg.test()'
# The Qiskit tests run only when Python + qiskit are available
# (set ENV["MOLKET_SKIP_QISKIT"]="1" to skip them).

using Test
using LinearAlgebra
using Random
using MolKet

# independent reference: operator of a 1-qubit gate built directly from bit manipulation
function ref_apply(sv, U, target, n; controls=Int[], big_endian=true)
    out = zeros(ComplexF64, length(sv))
    pos(k) = big_endian ? n - 1 - k : k           # bit position of qubit k in the index
    for i in 0:2^n-1
        if all(c -> (i >> pos(c)) & 1 == 1, controls)
            b = (i >> pos(target)) & 1
            i0 = i & ~(1 << pos(target))
            for bp in 0:1
                j = i0 | (bp << pos(target))
                out[j+1] += U[bp+1, b+1] * sv[i+1]
            end
        else
            out[i+1] += sv[i+1]
        end
    end
    return out
end

@testset "MolKet.jl" begin

@testset "gates" begin
    for G in (q.X, q.Y, q.Z, q.H, q.S, q.S_dag, q.T, q.T_dag, q.SX, q.II)
        @test is_unitary(G)
    end
    θ = 0.37
    @test q.Rz(θ) ≈ Diagonal([exp(-im*θ/2), exp(im*θ/2)])
    @test q.Rz(θ) ≈ Rz_gate1(θ)
    @test q.Rx(θ) ≈ [cos(θ/2) -im*sin(θ/2); -im*sin(θ/2) cos(θ/2)]
    @test q.Ry(θ) ≈ [cos(θ/2) -sin(θ/2); sin(θ/2) cos(θ/2)]
    @test q.P(θ) ≈ q.P(lambda=θ) ≈ Diagonal([1, exp(im*θ)])
    @test q.SX * q.SX ≈ q.X
    # controlled gates (fixed matrices)
    @test q.CRz(0, 1, θ) ≈ Diagonal([1, 1, exp(-im*θ/2), exp(im*θ/2)])
    @test is_unitary(q.CH(0, 1)) && is_unitary(q.CH(1, 0))
    U = q.U(theta=0.3, phi=0.2, lambda=0.1)
    CU = q.CU(0, 1, 0.3, 0.2, 0.1)
    @test CU[3:4, 3:4] ≈ U
    @test is_unitary(q.C_U(1, 0; theta=0.3, phi=0.2, lambda=0.1, gamma=0.4))
    @test is_unitary(q.XX(0.3, false))
end

@testset "tensor library" begin
    n = 3
    @test Matrix(q_T2D(q.X, 0, n; big_endian=true))[:, 1] == I(8)[:, 5]   # |100>
    @test Matrix(q_T2D(q.X, 0, n; big_endian=false))[:, 1] == I(8)[:, 2]  # |001> (Qiskit)
    rng = MersenneTwister(1)
    for be in (true, false), (t, c) in ((2, [0]), (0, [2]), (1, [0, 2]), (0, [1, 2]))
        sv = normalize(randn(rng, ComplexF64, 2^n))
        G = q_Tctrl(q.H, t, c, n; big_endian=be)
        @test G * sv ≈ ref_apply(sv, q.H, t, n; controls=c, big_endian=be)
    end
    @test Matrix(q_CU_T8D(q.X, 0, 1, 2, 3)) ≈ q.CCX(0, 1, 2)
    @test Matrix(q_T4D(q.X, 1, 2; qcontrol=0)) ≈ q.CX(0, 1)
end

@testset "circuits" begin
    rng = MersenneTwister(2)
    for be in (true, false)
        n = 4
        qc = qc_init(n; big_endian=be)
        sv = zeros(ComplexF64, 2^n); sv[1] = 1
        for _ in 1:30
            t = rand(rng, 0:n-1)
            g = rand(rng, (q.H, q.X, q.Y, q.S, q.T))
            kind = rand(rng, 1:4)
            if kind == 1
                op(qc, g, t); sv = ref_apply(sv, g, t, n; big_endian=be)
            elseif kind == 2
                c = rand(rng, setdiff(0:n-1, t))
                op(qc, g, t; q1_control=c); sv = ref_apply(sv, g, t, n; controls=[c], big_endian=be)
            elseif kind == 3
                c1, c2 = rand(rng, setdiff(0:n-1, t), 2)
                c1 == c2 && continue
                op(qc, g, t; q1_control=c1, q2_control=c2)
                sv = ref_apply(sv, g, t, n; controls=[c1, c2], big_endian=be)
            else
                a = 2pi*rand(rng)
                op(qc, q.Ry, t; theta=a); sv = ref_apply(sv, q.Ry(a), t, n; big_endian=be)
            end
        end
        @test qc.state_vector ≈ sv
        @test qc.qc_matrix * [i == 1 ? 1 : 0 for i in 1:2^n] ≈ sv
    end
    # basis labels: X on q0
    qb = qc_init(3); op(qb, q.X, 0)
    @test qb.q_bits[argmax(abs.(qb.state_vector))] == "100"
    ql = qc_init(3; big_endian=false); op(ql, q.X, 0)
    @test ql.q_bits[argmax(abs.(ql.state_vector))] == "001"
    # parametrised gates
    qc = qc_init(1); op(qc, q.P, 0, lambda=pi/2); @test qc.instructions[end].name == "p"
    qc = qc_init(1); op(qc, q.U, 0, theta=pi, phi=0.0, lambda=0.0)
    @test abs(qc.state_vector[2]) ≈ 1
    # user gate updates the state vector
    qc = qc_init(2); op(qc, kron(q.X, q.II), 0; user_gate=true)
    @test qc.state_vector ≈ [0, 0, 1, 0]
    # custom initial state
    qc = qc_init(1; c_sv=[0, 1]); op(qc, q.X, 0); @test qc.state_vector ≈ [1, 0]
    @test_throws ErrorException qc_init(1; c_sv=[1, 1])
    @test gate_label(q.H) == "h" && gate_label(q.Rx) == "rx"
end

@testset "measurements" begin
    qc = qc_init(2); op(qc, q.X, 0)                         # |10>
    tab = measure_state(qc, 1000; plot=false)
    @test tab[1, 1] == "10" && tab[1, 4] == 1000            # was mislabelled before the fix
    qc = qc_init(3; big_endian=false); op(qc, q.H, 0); op(qc, q.X, 2)
    c = sample_counts(qc, 20000; rng=MersenneTwister(3))
    @test Set(keys(c)) == Set(["100", "101"])
    @test abs(c["100"]/20000 - 0.5) < 0.02
    @test marginal_counts(c, [2], 3, false) == Dict("1" => 20000)
    _, sv0, sv1, p0, p1 = z_measure(qc_init(1), 0; show=false)
    @test p0 ≈ 1 && p1 == 0 && !any(isnan, sv1)
    qc = qc_init(2); op(qc, q.H, 0); op(qc, q.X, 1, q1_control=0)
    qc, out = measure_qubits(qc, [0]; rng=MersenneTwister(4))
    @test abs2(qc.state_vector[out[1] == 0 ? 1 : 4]) ≈ 1
    @test sum(values(probabilities(qc))) ≈ 1
    for be in (true, false)
        qr3 = qc_init(3; big_endian=be); op(qr3, q.Ry, 2, theta=0.8); op(qr3, q.H, 0)
        ρ = reduced_density_matrix(qr3, [2])
        @test ρ ≈ q.Ry(0.8)[:, 1] * q.Ry(0.8)[:, 1]'
        @test state_fidelity(ρ, q.Ry(0.8)[:, 1]) ≈ 1
        ρ01 = reduced_density_matrix(qr3, [2, 0])
        @test ρ01 ≈ (v = kron(q.Ry(0.8)[:, 1], q.H[:, 1]); v * v')
    end
end

@testset "utilities" begin
    A = [1.0 0; 0 1; 0 0; 1 1]
    S, p = MK_sortrows(A)
    @test S == [0.0 0; 0 1; 1 0; 1 1] && A[p[:, 1], :] == S
    @test str2int("101") == 5 && str2bin("101") == [1, 0, 1]
end

@testset "chemistry library" begin
    N = 8
    Q = Qcan_p1(N + 6)
    @test Qcan_p2(N) ≈ (Q^2)[1:N, 1:N]
    @test Qcan_p3(N) ≈ (Q^3)[1:N, 1:N]
    @test Qcan_p4(N) ≈ (Q^4)[1:N, 1:N]
    a, ad = a_Op(N+4), adag_Op(N+4)
    ref4 = (ad^4 + 4ad^3*a + 6ad^2*a^2 + 4ad*a^3 + a^4 + 6ad^2 + 12ad*a + 6a^2 + 3I)/4
    @test Qcan_p4(N) ≈ ref4[1:N, 1:N]
    E, _ = Heig(H_harm(N; omega=0.01))
    @test E ≈ 0.01 .* ((0:N-1) .+ 0.5)
    S, _, _ = prob_hoWFs(30; nmax=12)
    @test S ≈ I(13) atol=1e-10
    x, w, grid, wt = gauss_hermite_quadratures(20, 2.0, 0.5, 1.0)
    @test sum(w .* exp.(-x.^2)) ≈ sqrt(pi)
    @test grid ≈ 1.0 .+ x ./ 1.0               # alpha = sqrt(2*0.5) = 1
    xl, wl = gauss_laguerre_quadratures(12)
    @test sum(wl .* exp.(-xl) .* xl.^2) ≈ 2.0
    @test psi_3Dhydrogen(2, 1, 0, 1.0, 0.3, 0.0)[2] ≈ -1/8
    H1 = H_ho1D(H_harm(4; omega=1.0), 0:3, range(-4, 4, length=41))
    @test length(H1.Ev) == 4
    @test abs(Ylm(2, -1, 0.4, 0.3) - (-1)^1 * conj(Ylm(2, 1, 0.4, 0.3))) < 1e-12
end

@testset "Pauli algebra" begin
    rng = MersenneTwister(5)
    for n in 1:4
        A = randn(rng, ComplexF64, 2^n, 2^n); H = A + A'
        terms = pauli_decompose(H)
        @test pauli_hamiltonian_matrix(terms) ≈ H
        ψ = normalize(randn(rng, ComplexF64, 2^n))
        @test expectation_value(ψ, terms) ≈ real(dot(ψ, H*ψ))
    end
    @test pauli_matrix("XY") ≈ kron(q.X, q.Y)
    t = pauli_decompose(kron(q.Z, q.II))
    @test length(t) == 1 && t[1].label == "ZI"
    # counts-based energy == exact energy in the large-shot limit
    H = pauli_hamiltonian_matrix([PauliTerm("ZZ", 0.5), PauliTerm("XI", 0.3), PauliTerm("IY", -0.2)])
    qc = qc_init(2); op(qc, q.H, 0); op(qc, q.Ry, 1, theta=0.7); op(qc, q.S, 1)
    E, _ = estimate_energy_shots(qc, pauli_decompose(H), 200_000; rng=MersenneTwister(6))
    @test abs(E - expectation_value(qc.state_vector, H)) < 0.01
end

@testset "vibrational spectra" begin
    ω = 1500cm1
    lv = vib_levels(H_vib1D(10; omega=ω))
    @test lv.levels_cm1[2] ≈ 1500 && lv.zpe_cm1 ≈ 750
    # quartic perturbation theory: E_n ≈ ω(n+1/2) + u (6n² + 6n + 3)/4
    u = 1e-7
    lv = vib_levels(H_vib1D(30; omega=ω, u=u))
    @test abs(lv.levels_cm1[2] - (1500 + 3u/cm1)) < 0.01
    c = vib_constants_qcan(h=0.24379, g1=-0.0030609, t111=0.30667, u1111=0.31927)
    @test c.omega/cm1 ≈ 1343.1154739 atol=1e-4
    @test c.g ≈ -484.9598e-6 atol=1e-9
    @test c.t ≈ 203.2777e-6 atol=1e-9
    @test c.u ≈ 8.3825e-6 atol=1e-9
    H = H_vib1D(4; omega=c.omega, g=c.g, t=c.t, u=c.u)
    E = eigvals(Symmetric(H))
    for enc in (:binary, :unary)
        Hq, terms, nq = qubit_hamiltonian(H; encoding=enc)
        @test nq == (enc == :binary ? 2 : 4)
        @test eigvals(Hermitian(Hq))[1:4] ≈ E
    end
    Hq, terms, _ = qubit_hamiltonian(H_vib1D(3; omega=ω); encoding=:binary)
    @test eigvals(Hermitian(Hq))[1:3] ≈ ω .* [0.5, 1.5, 2.5]       # padding pushed up
    lines = ir_transitions(vib_levels(H_vib1D(20; omega=ω)).E, vib_levels(H_vib1D(20; omega=ω)).V)
    @test length(lines) == 1 && lines[1].nu_cm1 ≈ 1500             # harmonic + linear dipole
    S = broaden_spectrum([1000.0], [1.0]; grid=[990.0, 1000.0, 1005.0], fwhm=10)
    @test S ≈ [0.2, 1.0, 0.5]
    lvT = vib_levels(H_vib1D(20; omega=ω, u=1e-6))
    Lr = ir_transitions(lvT.E, lvT.V; T=3000, weight=:raman)
    Li = ir_transitions(lvT.E, lvT.V; T=3000, weight=:ir)
    Dr = Dict((l.i, l.f) => l for l in Lr)
    ratio = [li.intensity / Dr[(li.i, li.f)].intensity / li.nu_cm1 for li in Li
             if haskey(Dr, (li.i, li.f)) && li.intensity > 1e-6]               # I_ir/I_raman ∝ ν
    @test all(r -> isapprox(r, ratio[1]; rtol=1e-6), ratio)
end

@testset "He-CO2 potential" begin
    can_build = Sys.which(get(ENV, "FC", "gfortran")) !== nothing ||
                isfile(joinpath(MOLKET_ROOT, "lib_potential", "HeCO2potv2.so")) && Sys.isapple() && Sys.ARCH == :aarch64
    if can_build
        d = read_mixed_data(joinpath(MOLKET_ROOT, "lib_potential", "Vpot_heco2_refdata.dat"))
        @test all(isapprox(heco2pot(r[2], r[3], r[4], r[5]; unit=:cm1), r[6]; rtol=1e-10, atol=1e-10) for r in d)
        R, V = heco2pot_grid1D(var="theta", lower=0.0, upper=180.0, step=30.0, R=6.0)
        @test V ≈ reverse(V)                                     # θ -> π - θ symmetry at Q = 0
    else
        @info "no Fortran compiler: skipping the He-CO2 potential tests"
    end
end

@testset "VQE / VQD" begin
    c = vib_constants_qcan(h=0.24379, g1=-0.0030609, t111=0.30667, u1111=0.31927)
    H = H_vib1D(4; omega=c.omega, g=c.g, t=c.t, u=c.u)
    E = eigvals(Symmetric(H))
    _, terms, nq = qubit_hamiltonian(H)
    r = vqe(terms, nq; reps=2, restarts=2)
    @test abs(r.energy - E[1]) / cm1 < 1e-3
    d = vqd(terms, nq, 4; reps=2, restarts=3)
    @test maximum(abs.(d.energies .- E)) / cm1 < 0.05
end

@testset "optimisers" begin
    rosen(x) = (1 - x[1])^2 + 100*(x[2] - x[1]^2)^2
    x, fx, _ = lbfgs(rosen, x -> fd_gradient(rosen, x), [-1.2, 1.0]; maxiter=500)
    @test x ≈ [1.0, 1.0] atol=1e-4
    quad(x) = sum(abs2, x .- [0.3, -0.7, 1.1])
    @test fd_gradient(quad, zeros(3)) ≈ -2 .* [0.3, -0.7, 1.1] atol=1e-6
    xs, fs = spsa(quad, zeros(3); maxiter=400, rng=MersenneTwister(3))
    @test fs < 1e-2
    xw, fw = spsa(quad, [0.3, -0.7, 1.1]; maxiter=20, step=0.02, c=0.05, rng=MersenneTwister(3))
    @test fw < 1e-12                       # a warm start at the optimum stays there
end

@testset "sinc-DVR (CO2 monomer, MC-DWBA paper)" begin
    m = co2_mode(:nu1)
    @test reduced_mass(m)/amu ≈ 1.0 atol=1e-3                        # "effective mass 1 u"
    w = harmonic_frequency(m) * au2cm1
    @test w ≈ 1346.1 atol=0.5
    @test harmonic_frequency(co2_mode(:nu3)) * au2cm1 ≈ 2408.7 atol=2.0   # rounded c_i, k of the paper
    @test au2cm1 / (2*moment_of_inertia(m, 0.0)) ≈ 0.39 atol=0.005    # rotational constant
    ham = dvr_hamiltonian(m; n_qubits=4)
    E, V = dvr_solve(ham)
    @test E[1:4] ≈ w .* ((0:3) .+ 0.5) atol=0.01
    @test V' * V ≈ I
    E2, _ = dvr_solve(dvr_hamiltonian(m; n_qubits=4, j=2))
    @test E2[1] - E[1] ≈ 6*0.39 atol=0.01
    Q = dvr_transition_matrix(ham, V[:, 1:2])
    @test abs(Q[1, 2]) ≈ 1/sqrt(2*reduced_mass(m)*harmonic_frequency(m)) atol=1e-6
    # spline and tabulated potential (absolute energies, minimum subtracted)
    x = range(-1.0, 1.0, length=41)
    s = CubicSpline(x, sin.(2 .* x))
    @test s(0.33) ≈ sin(0.66) atol=1e-5
    @test spline_derivative(s, 0.33) ≈ 2cos(0.66) atol=1e-3
    q = range(-1.2, 1.2, length=29)
    pot = TabulatedPotential(q, 0.5*m.k_harm .* q.^2 .- 188.0)
    Et, _ = dvr_solve(dvr_hamiltonian(m; potential=pot))
    @test Et[1:3] ≈ E[1:3] atol=0.05
    path = tempname()
    open(path, "w") do io
        println(io, "# Q  V")
        for t in q; println(io, t, "  ", 0.5*m.k_harm*t^2 * au2cm1); end
    end
    @test read_potential(path; energy_unit=:cm1)(0.4) ≈ 0.5*m.k_harm*0.16 atol=1e-7
    # qubit mapping and VQD with gradients
    H = dvr_matrix(dvr_hamiltonian(m; n_qubits=3); unit=:cm1)
    terms = pauli_decompose(H; tol=1e-8)
    @test pauli_hamiltonian_matrix(terms) ≈ H atol=1e-6
    θ = randn(MersenneTwister(1), 12); θr = randn(MersenneTwister(2), 12)
    for be in (true, false)
        @test ry_cx_state(3, θ; reps=3, big_endian=be) ≈ ry_cx_ansatz(3, θ; reps=3, big_endian=be).state_vector
    end
    ov = abs2(dot(ry_cx_state(3, θr; reps=3), ry_cx_state(3, θ; reps=3)))
    @test abs2(ry_cx_overlap_circuit(3, θ, θr; reps=3).state_vector[1]) ≈ ov
    @test overlap_from_counts(Dict("000" => 30, "010" => 70)) ≈ 0.3
    cost(t) = (ψ = ry_cx_state(3, t; reps=3); dot(ψ, H, ψ))
    @test parameter_shift_gradient(cost, θ) ≈ fd_gradient(cost, θ) rtol=1e-5
    Eex = eigvals(Symmetric(H))
    d = vqd(terms, 3, 2; reps=3, beta=1e4, restarts=4, optimizer=:lbfgs)
    @test d.energies ≈ Eex[1:2] atol=0.01
    r = vqe(terms, 3; reps=3, restarts=3, optimizer=:lbfgs)
    @test r.energy ≈ Eex[1] atol=0.01
    # VQD loop with user-supplied (here exact) energy and overlap functions
    en(t) = cost(t)
    ovl(t, tr) = dot(ry_cx_state(3, tr; reps=3), ry_cx_state(3, t; reps=3))^2
    c = vqd_custom(en, ovl, 12, 2; beta=1e4, initial_thetas=d.thetas, maxiter=10)
    @test c.energies ≈ Eex[1:2] atol=0.5
end

qiskit_ok = get(ENV, "MOLKET_SKIP_QISKIT", "0") != "1" && try
    qiskit_check()["qiskit"] !== nothing
catch
    false
end

if qiskit_ok
@testset "Qiskit bridge" begin
    rng = MersenneTwister(7)
    for be in (true, false)
        qc = qc_init(3; big_endian=be)
        op(qc, q.H, 0); op(qc, q.X, 2, q1_control=0); op(qc, q.Ry, 1, theta=0.4)
        op(qc, q.P, 2, lambda=0.3); op(qc, q.Rz, 0, theta=1.1); op(qc, q.U, 1, theta=0.2, phi=0.5, lambda=0.7)
        op(qc, q.X, 1, q1_control=0, q2_control=2); op(qc, q.T, 2, q1_control=1)
        op(qc, [cos(0.3) -sin(0.3); sin(0.3) cos(0.3)], 0)            # custom 2x2 gate
        @test qiskit_statevector(qc) ≈ qc.state_vector
        U = Matrix(qr(randn(rng, ComplexF64, 8, 8)).Q)
        op(qc, U, 0; user_gate=true)
        @test qiskit_statevector(qc) ≈ qc.state_vector
        # counts labels
        qx = qc_init(3; big_endian=be); op(qx, q.X, 0)
        c = qiskit_counts(qx; shots=100, backend="statevector")
        @test c == Dict(qx.q_bits[argmax(abs.(qx.state_vector))] => 100)
        @test qiskit_counts(qx; shots=50, backend="aer", measure=[0, 1]) == Dict("10" => 50)
        # initial state
        qi = qc_init(2; big_endian=be, c_sv=normalize(ComplexF64[1, 2im, 3, 4]))
        op(qi, q.H, 1)
        @test qiskit_statevector(qi) ≈ qi.state_vector
        # estimator and counts-based energies
        H = pauli_hamiltonian_matrix([PauliTerm("ZZI", 0.5), PauliTerm("XIY", 0.3), PauliTerm("IIZ", -0.2)])
        terms = pauli_decompose(H)
        Eex = expectation_value(qc.state_vector, H)
        Eest, _, _ = qiskit_estimate(qc, terms; backend="statevector")
        @test Eest ≈ Eex atol=1e-8
        Ec, _, _ = qiskit_energy_from_counts(qc, terms; backend="aer", shots=200_000)
        @test abs(Ec - Eex) < 0.01
    end
    A = readout_calibration(2; backend="aer", shots=1000)
    @test A ≈ I(4)
    mc = mitigate_counts(Dict("01" => 10, "10" => 30), A, ["00", "01", "10", "11"])
    @test keys(mc) == Set(["01", "10"]) && mc["01"] ≈ 10 && mc["10"] ≈ 30
    @test occursin("ccx q[0],q[1],q[2];", to_qasm(begin
        qc = qc_init(3); op(qc, q.X, 2, q1_control=0, q2_control=1); qc end))
end
else
    @info "Qiskit not available: skipping the Qiskit bridge tests"
end

end
