using OrdinaryDiffEq, OrdinaryDiffEqFIRK
include(joinpath(@__DIR__, "prelude.jl"))
for name in ARGS
    m = Module()
    Core.eval(m, :(include(path) = Base.include($m, path)))
    Base.include(Main, abspath("build/rb-$name.jl"))
    vals = parse.(Float64, split(read("build/rb-$name.txt", String)))
    n, np = Int(vals[1]), Int(vals[2])
    y0, pars = vals[3:(2 + n)], vals[(3 + n):(2 + n + np)]
    prob = ODEProblem{true}((d, y, p, t) -> Base.invokelatest(rhs!, d, y, p, t), y0, (0.0, 500.0), pars)
    ref = Base.invokelatest(solve, prob, RadauIIA5(); reltol = 1e-13, abstol = 1e-13, save_everystep = false).u[end]
    for tol in (1e-6, 1e-8)
        s = solve(prob, RadauIIA5(); reltol = tol, abstol = tol, save_everystep = false)
        println(name, " ", tol, " ", s.retcode, " err ", maximum(abs.(s.u[end] .- ref) ./ (abs.(ref) .+ 1e-6)), " acc ", s.stats.naccept, " jac ", s.stats.njacs)
    end
end
