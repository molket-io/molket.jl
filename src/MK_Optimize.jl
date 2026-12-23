module MK_Optimize
# © MolKet 2026, MIT License — www.molket.io
# Dependency-free optimisers for variational quantum algorithms:
#   - lbfgs : limited-memory BFGS with a backtracking line search, for exact
#             (state-vector) cost functions with gradients (e.g. parameter shift);
#   - spsa  : simultaneous perturbation stochastic approximation, two cost
#             evaluations per iteration whatever the number of parameters; the
#             usual choice for noisy cost functions (shots, real hardware);
#   - fd_gradient : central finite differences.
# (Nelder–Mead is in MK_VQE.)
# ==================================================================
# Author: Taha Selim, Dec 2026
# Maintained by: Taha Selim
# ==================================================================

using LinearAlgebra
using Random

export lbfgs, spsa, fd_gradient

"""
    fd_gradient(f, x; h=1e-6) -> Vector

Central finite-difference gradient of `f` at `x`.

Author: Taha Selim, Dec 2026.
"""
function fd_gradient(f, x::AbstractVector; h::Real=1e-6)
    # Author: Taha Selim, Dec 2026
    g = zeros(length(x))
    xp = float.(collect(x))
    for i in eachindex(xp)
        x0 = xp[i]
        xp[i] = x0 + h; fp = f(xp)
        xp[i] = x0 - h; fm = f(xp)
        xp[i] = x0
        g[i] = (fp - fm) / (2h)
    end
    return g
end

"""
    lbfgs(f, grad, x0; maxiter=1000, memory=10, gtol=1e-9, ftol=1e-14, callback=nothing)
        -> (xmin, fmin, iterations)

Limited-memory BFGS minimiser. `grad(x)` returns the gradient (use
`x -> fd_gradient(f, x)` if none is available). `callback(f)` is called once
per iteration with the current value.

Author: Taha Selim, Dec 2026.
"""
function lbfgs(f, grad, x0::AbstractVector; maxiter::Int=1000, memory::Int=10,
               gtol::Real=1e-9, ftol::Real=1e-14, callback=nothing)
    # Author: Taha Selim, Dec 2026
    x = float.(collect(x0))
    fx = f(x); g = grad(x)
    S = Vector{Vector{Float64}}(); Y = Vector{Vector{Float64}}()
    it = 0
    while it < maxiter
        it += 1
        norm(g, Inf) < gtol && break
        # two-loop recursion: d = -H g
        d = -copy(g)
        k = length(S)
        alpha = zeros(k)
        for i in k:-1:1
            alpha[i] = dot(S[i], d) / dot(Y[i], S[i])
            d .-= alpha[i] .* Y[i]
        end
        k > 0 && (d .*= dot(S[end], Y[end]) / dot(Y[end], Y[end]))
        for i in 1:k
            b = dot(Y[i], d) / dot(Y[i], S[i])
            d .+= (alpha[i] - b) .* S[i]
        end
        slope = dot(g, d)
        if slope >= 0                       # not a descent direction: restart
            d = -copy(g); slope = dot(g, d); empty!(S); empty!(Y)
        end
        # backtracking (Armijo) line search
        t = k == 0 ? min(1.0, 1 / norm(g)) : 1.0
        xn = x .+ t .* d; fn = f(xn)
        nls = 0
        while fn > fx + 1e-4 * t * slope && nls < 40
            t *= 0.5; xn = x .+ t .* d; fn = f(xn); nls += 1
        end
        fn > fx && break                    # no progress possible
        gn = grad(xn)
        s = xn .- x; y = gn .- g
        if dot(s, y) > 1e-12 * norm(s) * norm(y)
            push!(S, s); push!(Y, y)
            length(S) > memory && (popfirst!(S); popfirst!(Y))
        end
        converged = abs(fx - fn) <= ftol * max(abs(fx), abs(fn), 1.0)
        x, fx, g = xn, fn, gn
        callback === nothing || callback(fx)
        converged && break
    end
    return x, fx, it
end

"""
    spsa(f, x0; maxiter=300, step=0.1, c=0.1, alpha=0.602, gamma=0.101,
         rng=Random.default_rng(), callback=nothing) -> (xbest, fbest)

Simultaneous perturbation stochastic approximation. `step` is the size (rad) of
the first update and `c` of the perturbation: use small values (e.g. 0.02 and
0.05) when warm-starting near a known optimum. Returns the best point visited,
so a warm start cannot end up worse than it began (within the noise of `f`).

Author: Taha Selim, Dec 2026.
"""
function spsa(f, x0::AbstractVector; maxiter::Int=300, step::Real=0.1, c::Real=0.1,
              alpha::Real=0.602, gamma::Real=0.101, rng=Random.default_rng(),
              callback=nothing)
    # Author: Taha Selim, Dec 2026
    x = float.(collect(x0))
    A = 0.1 * maxiter
    # calibrate the gain so that the first update moves about `step`
    g0 = 0.0
    for _ in 1:5
        delta = rand(rng, (-1.0, 1.0), length(x))
        g0 += abs(f(x .+ c .* delta) - f(x .- c .* delta)) / (2c) / 5
    end
    a = step * (A + 1)^alpha / max(g0, 1e-12)
    xbest = copy(x); fbest = f(x)
    for k in 1:maxiter
        ak = a / (k + A)^alpha
        ck = c / k^gamma
        delta = rand(rng, (-1.0, 1.0), length(x))
        fp = f(x .+ ck .* delta); fm = f(x .- ck .* delta)
        fest = (fp + fm) / 2                 # estimate of f at the current x
        fest < fbest && ((xbest, fbest) = (copy(x), fest))
        x = x .- ak .* (fp - fm) / (2ck) .* delta
        callback === nothing || callback(fest)
    end
    flast = f(x)
    flast < fbest && ((xbest, fbest) = (x, flast))
    return xbest, fbest
end

end # module
