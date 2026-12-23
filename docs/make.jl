# Build the documentation:  julia --project=docs docs/make.jl
# Author: Taha Selim, Nov 2026
using Documenter, MolKet

makedocs(
    sitename = "MolKet.jl",
    authors = "Taha Selim, Alain Chancé",
    modules = [MolKet],
    format = Documenter.HTML(prettyurls = get(ENV, "CI", "false") == "true"),
    pages = ["Home" => "index.md", "Quantum circuits" => "circuits.md",
             "Chemistry library" => "chemistry.md", "Vibrational spectra" => "vibrational_spectra.md",
             "Qiskit bridge" => "qiskit_bridge.md", "API reference" => "api.md"],
    checkdocs = :none,
    warnonly = true,
)
