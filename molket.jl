## MolKet.jl — compatibility loader
# MolKet is now a standard Julia package (src/MolKet.jl). Recommended use:
#
#     using Pkg; Pkg.develop(path="path/to/molket.jl")   # once
#     using MolKet
#
# This file keeps old scripts and notebooks working: `include("path/to/molket.jl")`
# activates the examples environment (examples/Project.toml), develops MolKet
# from this folder the first time, and loads MolKet and Plots.
import Pkg
let root = @__DIR__, env = joinpath(@__DIR__, "examples")
    Pkg.activate(env; io=devnull)
    isfile(joinpath(env, "Manifest.toml")) || (Pkg.develop(path=root); Pkg.instantiate())
end
using MolKet
using Plots
