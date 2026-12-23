module MolKetPlotsExt
# Plotting helpers of MolKet.jl, loaded automatically after `using Plots`.
# © MolKet 2023-2026, MIT License — www.molket.io
# ==================================================================
# Author: Taha Selim (plot_bas4shots, 2023-12-28)
# Updated and maintained by: Taha Selim, Nov 2026
#   - moved to a package extension (Plots.jl is optional).
#   - fixed the start index of the last figure when n_dim is not a multiple of 8.
#   - new: plot_counts for MolKet/Qiskit counts dictionaries.
# ==================================================================

using MolKet
using Plots

"""
    plot_bas4shots(event_table, qc; fig_format="png", save_fig=true)

Bar charts (8 states per figure) of the number of shots per basis state.

Author: Taha Selim (2023-12-28). Updated and maintained by: Taha Selim (Nov 2026).
"""
function MolKet.measurements.plot_bas4shots(event_table, qc; fig_format="png", save_fig=true,
                                            states_per_plot::Int=8)
    # plot the bar chart of the number of shots per basis/state.
    # Author: Taha Selim
    # Date: 2023-12-28
    # Updated and maintained by: Taha Selim, Nov 2026
    n_dim = size(event_table, 1)
    labels = "|" .* string.(event_table[:, 1]) .* ">"
    n_plots = Int(ceil(n_dim / states_per_plot))
    figs = Any[]
    for iplot in 1:n_plots
        start_state = (iplot-1)*states_per_plot + 1
        end_state = min(iplot*states_per_plot, n_dim)
        p = bar(labels[start_state:end_state], Int.(event_table[start_state:end_state, 4]),
                label="shots", xlabel="basis", ylabel="shots", legend=false,
                title="shots per basis: $start_state to $end_state")
        display(p)
        push!(figs, p)
        if save_fig
            savefig(p, "shots_per_basis_state_$(iplot).$(fig_format)")
        end
    end
    return figs
end

"""
    plot_counts(counts; title="counts", normalize=false, sort_by=:label, kwargs...)

Bar chart of a counts dictionary (`sample_counts`, `qiskit_counts`, ...).
Several dictionaries can be compared: `plot_counts([c1, c2]; labels=["MolKet" "Qiskit"])`.

Author: Taha Selim, Nov 2026.
"""
function MolKet.measurements.plot_counts(counts::AbstractDict; kwargs...)
    # Updated and maintained by: Taha Selim, Nov 2026
    return MolKet.measurements.plot_counts([counts]; kwargs...)
end

function MolKet.measurements.plot_counts(counts::AbstractVector; title="counts",
                                         normalize::Bool=false, labels=nothing,
                                         sort_by::Symbol=:label, kwargs...)
    # Author: Taha Selim, Nov 2026
    keys_all = sort(unique(vcat([collect(keys(c)) for c in counts]...)))
    if sort_by == :count
        tot = [sum(get(c, k, 0) for c in counts) for k in keys_all]
        keys_all = keys_all[sortperm(tot, rev=true)]
    end
    Y = zeros(length(keys_all), length(counts))
    for (j, c) in enumerate(counts)
        s = normalize ? sum(values(c)) : 1
        for (i, k) in enumerate(keys_all)
            Y[i, j] = get(c, k, 0) / s
        end
    end
    lab = labels === nothing ? permutedims(["set $j" for j in 1:length(counts)]) : labels
    xs = "|" .* keys_all .* ">"
    if length(counts) == 1
        return bar(xs, Y[:, 1]; title=title, legend=false,
                   ylabel=normalize ? "probability" : "counts", kwargs...)
    end
    nb = length(counts); w = 0.8/nb
    p = plot(; title=title, ylabel=normalize ? "probability" : "counts",
             xticks=(1:length(xs), xs), kwargs...)
    for j in 1:nb
        bar!(p, (1:length(xs)) .+ (j - (nb+1)/2)*w, Y[:, j]; bar_width=w, label=lab[j])
    end
    return p
end

end # module
