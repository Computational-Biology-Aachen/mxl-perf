# Prints RadauIIA5's solver counters for one generated model. usage: stats.jl MODEL.jl INPUT T_END TOL
using OrdinaryDiffEq, OrdinaryDiffEqFIRK
include(joinpath(@__DIR__, "prelude.jl"))
Base.include(@__MODULE__, abspath(ARGS[1]))
vals = parse.(Float64, split(read(ARGS[2], String)))
n, np = Int(vals[1]), Int(vals[2])
y0, pars = vals[3:(2 + n)], vals[(3 + n):(2 + n + np)]
t_end, tol = parse(Float64, ARGS[3]), parse(Float64, ARGS[4])
prob = ODEProblem{true}((d, y, p, t) -> Base.invokelatest(rhs!, d, y, p, t), y0, (0.0, t_end), pars)
s = solve(prob, RadauIIA5(); reltol = tol, abstol = tol, save_everystep = true, dense = false).stats
println("nf=", s.nf, " nw=", s.nw, " nsolve=", s.nsolve, " njacs=", s.njacs, " nnonliniter=", s.nnonliniter, " nnonlinconvfail=", s.nnonlinconvfail, " accept=", s.naccept, " reject=", s.nreject)
