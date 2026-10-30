# RadauIIA5 with finite differences, ForwardDiff and a supplied Jacobian. Prints one JSON row per case.
# usage: jac_study.jl MODEL.jl JAC.jl INPUT T_END
using OrdinaryDiffEq, OrdinaryDiffEqFIRK
using ADTypes: AutoFiniteDiff
include(joinpath(@__DIR__, "prelude.jl"))
Base.include(@__MODULE__, abspath(ARGS[1]))
Base.include(@__MODULE__, abspath(ARGS[2]))

function main(args)
    vals = parse.(Float64, split(read(args[3], String)))
    n, np = Int(vals[1]), Int(vals[2])
    y0, pars = vals[3:(2 + n)], vals[(3 + n):(2 + n + np)]
    t_end = parse(Float64, args[4])
    f = ODEFunction{true}(rhs!; jac = jac!)
    cases = [
        ("fd", ODEProblem{true}(rhs!, y0, (0.0, t_end), pars), RadauIIA5(autodiff = AutoFiniteDiff())),
        ("ad", ODEProblem{true}(rhs!, y0, (0.0, t_end), pars), RadauIIA5()),
        ("analytic", ODEProblem{true}(f, y0, (0.0, t_end), pars), RadauIIA5()),
    ]
    J = zeros(n, n)
    t0 = time_ns()
    for _ in 1:20000
        jac!(J, y0, pars, 0.0)
    end
    jac_ns = (time_ns() - t0) / 20000
    println("{\"jac_ns\":$jac_ns}")
    for (name, prob, alg) in cases, tol in (1e-4, 1e-6, 1e-8, 1e-10)
        go() = solve(prob, alg; reltol = tol, abstol = tol, save_everystep = true, dense = false)
        go()
        go()
        t0 = time()
        go()
        single = time() - t0
        batch = single >= 0.005 ? 1 : floor(Int, 0.005 / max(single, 1e-7)) + 1
        res = Float64[]
        started = time()
        for i in 1:20
            i > 3 && time() - started > 2 && break
            t0 = time()
            for _ in 1:batch
                go()
            end
            push!(res, (time() - t0) / batch)
        end
        sol = go()
        s = sol.stats
        println("{\"jac\":\"$name\",\"tol\":$tol,\"median_s\":$(sort(res)[div(length(res), 2) + 1]),\"nf\":$(s.nf),\"njac\":$(s.njacs),\"nw\":$(s.nw),\"nsolve\":$(s.nsolve),\"newton\":$(s.nnonliniter),\"reject\":$(s.nreject),\"accept\":$(s.naccept),\"y_end\":[" * join(repr.(Float64.(sol.u[end])), ",") * "]}")
    end
end
main(ARGS)
