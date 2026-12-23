# Figures of the CO2 vibrational-spectra project (Plots.jl).
# © MolKet 2026, MIT License — www.molket.io
# Author: Taha Selim, Dec 2026

using Plots
using MolKet

const CO2_COLORS = ["#1f4e9c", "#c0392b", "#1e8449", "#7d3c98", "#b9770e", "#117a8b"]

"Potential, levels and wave functions: sinc-DVR lines, VQE markers; optional measured densities."
function plot_wavefunctions(path, ham, Eex, Vex, Eqc, Vqc, probs; title="", backend="")
    n = length(Eqc); Q = ham.grid
    qq = range(Q[1], Q[end], length=400)
    spacing = n > 1 ? (Eex[n] - Eex[1]) / (n - 1) : Eex[1]
    top = Eex[n] + 0.9 * spacing
    Vcm = [ham.potential(x) * au2cm1 for x in qq]
    chi_ex = dvr_wavefunction(ham, Vex[:, 1:n]); chi_qc = dvr_wavefunction(ham, Vqc)
    scale = 0.38 * spacing / maximum(abs, chi_ex)
    p1 = plot(qq, [v < 1.02top ? v : NaN for v in Vcm]; color=:gray25, lw=1.5, label="V(Q1)",
              xlabel="Q1", ylabel="Energy (cm⁻¹)", ylims=(0, top), title=title, titlefontsize=9,
              legend=:top, legendfontsize=7, grid=false, framestyle=:axes)
    for v in 1:n
        col = CO2_COLORS[mod1(v, length(CO2_COLORS))]
        hline!(p1, [Eex[v]]; color=col, lw=0.6, alpha=0.5, label="")
        plot!(p1, Q, Eex[v] .+ scale .* chi_ex[:, v]; color=col, lw=1.8,
              label=v == 1 ? "sinc-DVR (classical)" : "")
        scatter!(p1, Q, Eqc[v] .+ scale .* chi_qc[:, v]; color=:white, markerstrokecolor=col,
                 markerstrokewidth=1.5, ms=4, label=v == 1 ? "VQE / VQD (MolKet)" : "")
        annotate!(p1, Q[end], Eex[v] + 0.1 * spacing, text("v=$(v-1)", 8, col, :right))
    end
    if probs === nothing
        plot!(p1; size=(640, 580), dpi=180, top_margin=4Plots.mm)
        savefig(p1, path); return path
    end
    dens = chi_ex .^ 2; off = 1.15 * maximum(dens)
    p2 = plot(; xlabel="Q1", ylabel="|χ_v(Q1)|² (offset)", yticks=false, grid=false,
              xlims=(Q[1] - 0.1, Q[end] + 0.1),
              title="Measured densities\n$backend", titlefontsize=8, legend=:topleft,
              legendfontsize=7, framestyle=:axes)
    for v in 1:n
        col = CO2_COLORS[mod1(v, length(CO2_COLORS))]
        hline!(p2, [(v - 1) * off]; color=:gray80, lw=0.6, label="")
        plot!(p2, Q, (v - 1) * off .+ dens[:, v]; color=col, lw=1.8, label=v == 1 ? "sinc-DVR" : "")
        scatter!(p2, Q, (v - 1) * off .+ probs[v] ./ ham.dq; color=col, markershape=:square,
                 markerstrokecolor=:white, ms=4, label=v == 1 ? "sampled" : "")
        annotate!(p2, Q[end], (v - 1) * off + 0.12 * off, text("v=$(v-1)", 8, col, :right))
    end
    p = plot(p1, p2; layout=(1, 2), size=(1280, 580), dpi=180, left_margin=6Plots.mm,
             top_margin=4Plots.mm,
             bottom_margin=5Plots.mm)
    savefig(p, path)
    return path
end

"Stick diagram of the transition frequencies v=0 -> v."
function plot_spectrum(path, Eex, Eid, Em, dEm; title="", backend="")
    n = length(Eid)
    rows = Any[("sinc-DVR", Eex[2:n] .- Eex[1], nothing, "gray25"),
               ("VQE ideal", Eid[2:n] .- Eid[1], nothing, CO2_COLORS[1])]
    Em === nothing || push!(rows, ("measured", Em[2:n] .- Em[1], hypot.(dEm[2:n], dEm[1]), CO2_COLORS[2]))
    nr = length(rows)
    ttl = Em === nothing ? title : title * "\nmeasured on: $backend"
    p = plot(; xlabel="Transition frequency v=0 → v (cm⁻¹)", yticks=(1:nr, [r[1] for r in reverse(rows)]),
             ylims=(0.4, nr + 0.8), title=ttl, titlefontsize=8, legend=false, grid=false,
             size=(720, 360), dpi=180, bottom_margin=5Plots.mm, left_margin=4Plots.mm)
    for (k, (label, f, err, col)) in enumerate(reverse(rows))
        for (i, x) in enumerate(f)
            plot!(p, [x, x], [k - 0.32, k + 0.32]; color=col, lw=2.5)
            err === nothing || plot!(p, [x - err[i], x + err[i]], [k, k]; color=col, lw=1)
            annotate!(p, x, k + 0.45, text(string(round(x, digits=1)), 7, col))
        end
    end
    vline!(p, [1333.0]; color=:gray60, ls=:dot, lw=1)
    annotate!(p, 1333.0, 0.5, text(" exp. 1333", 7, :gray40, :left))
    savefig(p, path)
    return path
end

"Cost function per optimiser step of each state, relative to the exact level."
function plot_convergence(path, histories, Eex; title="")
    p = plot(; xlabel="Optimiser steps / cost evaluations", ylabel="|cost − E_v(DVR)| (cm⁻¹)",
             yscale=:log10, title=title, titlefontsize=9, legendfontsize=7, grid=false,
             size=(640, 400), dpi=180, left_margin=4Plots.mm)
    for (v, h) in enumerate(histories)
        isempty(h) && continue
        plot!(p, max.(abs.(h .- Eex[v]), 1e-10); color=CO2_COLORS[mod1(v, length(CO2_COLORS))],
              lw=1.3, label="v=$(v-1)")
    end
    savefig(p, path)
    return path
end
