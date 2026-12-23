module MK_HeCO2pot
# © MolKet 2024-2026, MIT License — www.molket.io
# Julia interface to the He–CO2(ν2) 4D potential energy surface
#   T. Selim, A. van der Avoird, G. C. Groenenboom, J. Chem. Phys. (2023)
# whose Fortran implementation is shipped in lib_potential/HeCO2potv2.f.
# ==================================================================
# Author: Taha Selim, Nov 2026 (the ccall interface was introduced in
#         examples/HeCO2_4Dpot_test.ipynb by Taha Selim and Alain Chancé, July 2024)
# Maintained by: Taha Selim
#   - the repository shipped only a macOS/arm64 HeCO2potv2.so, so the example
#     failed on Linux/Windows/Intel Macs. build_heco2pot() now compiles the
#     shared library for the current platform with gfortran.
# ==================================================================

using Libdl

using ..constants: cm1

export heco2pot, heco2pot_library, build_heco2pot, heco2pot_grid1D

const POT_DIR = normpath(joinpath(@__DIR__, "..", "..", "lib_potential"))
const _LIB = Ref{String}("")

"""
    build_heco2pot(; fc=get(ENV, "FC", "gfortran"), force=false) -> String

Compile `lib_potential/HeCO2potv2.f` into a shared library for this platform
(`lib_potential/HeCO2potv2_<os>_<arch>.<dlext>`) and return its path.

Author: Taha Selim, Nov 2026.
"""
function build_heco2pot(; fc::AbstractString=get(ENV, "FC", "gfortran"), force::Bool=false,
                        dir::AbstractString=POT_DIR)
    # Author: Taha Selim, Nov 2026
    lib = joinpath(dir, "HeCO2potv2_$(Sys.KERNEL)_$(Sys.ARCH).$(Libdl.dlext)")
    (isfile(lib) && !force) && return lib
    Sys.which(fc) === nothing && error("Fortran compiler `$fc` not found: install gfortran or set ENV[\"FC\"]")
    src = joinpath(POT_DIR, "HeCO2potv2.f")
    run(`$fc -O2 -fPIC -shared -std=legacy -o $lib $src`)
    return lib
end

"""
    heco2pot_library() -> String

Path of the potential library for this platform: a previously built
`HeCO2potv2_<os>_<arch>` library, the shipped macOS/arm64 `HeCO2potv2.so`
on Apple Silicon, or a freshly compiled one (needs gfortran).

Author: Taha Selim, Nov 2026.
"""
function heco2pot_library()
    # Author: Taha Selim, Nov 2026
    isempty(_LIB[]) || return _LIB[]
    built = joinpath(POT_DIR, "HeCO2potv2_$(Sys.KERNEL)_$(Sys.ARCH).$(Libdl.dlext)")
    shipped = joinpath(POT_DIR, "HeCO2potv2.so")
    _LIB[] = isfile(built) ? built :
             (Sys.isapple() && Sys.ARCH == :aarch64 && isfile(shipped)) ? shipped : build_heco2pot()
    return _LIB[]
end

"""
    heco2pot(R, Q, theta, phi; unit=:hartree) -> Float64

He–CO2(ν2) interaction energy for the Jacobi coordinates `R` (bohr), `theta`,
`phi` (radians) and the dimensionless bend normal coordinate `Q`.
`unit = :hartree` or `:cm1`.

Author: Taha Selim, Nov 2026 (Fortran PES: T. Selim, A. van der Avoird, G. C. Groenenboom).
"""
function heco2pot(R::Real, Q::Real, theta::Real, phi::Real; unit::Symbol=:hartree)
    # Author: Taha Selim, Nov 2026
    lib = heco2pot_library()
    vpot = Ref{Cdouble}(0.0)
    ccall(Libdl.dlsym(Libdl.dlopen(lib), :heco2potv2_), Cvoid,
          (Ref{Cdouble}, Ref{Cdouble}, Ref{Cdouble}, Ref{Cdouble}, Ref{Cdouble}),
          Float64(R), Float64(Q), Float64(theta), Float64(phi), vpot)
    return unit == :cm1 ? vpot[]/cm1 : vpot[]
end

"""
    heco2pot_grid1D(; var="R", lower, upper, step, R=5.7, Q=0.0, theta=90.0, phi=0.0, unit=:cm1)

1D cut of the potential along `var ∈ ("R","Q","theta","phi")` (angles in
degrees), the other coordinates fixed. Returns `(grid, V)`.

Author: Taha Selim, Nov 2026 (from grid1D_heco2potv2/plot1D_heco2potv2 of the
HeCO2 notebook, Taha Selim and Alain Chancé, July 2024).
"""
function heco2pot_grid1D(; var::AbstractString="R", lower::Real=4.0, upper::Real=6.0,
                         step::Real=0.1, R::Real=5.7, Q::Real=0.0, theta::Real=90.0,
                         phi::Real=0.0, unit::Symbol=:cm1)
    # Author: Taha Selim, Nov 2026
    grid = collect(lower:step:upper)
    V = similar(grid)
    for (i, x) in enumerate(grid)
        r, qq, th, ph = R, Q, theta, phi
        if var == "R"; r = x
        elseif var == "Q"; qq = x
        elseif var == "theta"; th = x
        elseif var == "phi"; ph = x
        else error("Invalid variable $var (use R, Q, theta or phi)")
        end
        V[i] = heco2pot(r, qq, deg2rad(th), deg2rad(ph); unit=unit)
    end
    return grid, V
end

end # module
