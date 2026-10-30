# One timed Julia case. Prints a JSON result as its last line.
# usage: run.jl ALG MODEL.jl INPUT T_END RTOL ATOL SAMPLES BUDGET_S NMAX N_GATE
const T_START = time()
using OrdinaryDiffEq, OrdinaryDiffEqFIRK, OrdinaryDiffEqRosenbrock, OrdinaryDiffEqBDF, LSODA
using ADTypes: AutoFiniteDiff
using SciMLBase: SciMLBase
const LOAD_S = time() - T_START
include(joinpath(@__DIR__, "prelude.jl"))
const ALGS = Dict(
    "lsoda" => () -> lsoda(),
    "RadauIIA5" => () -> RadauIIA5(),
    "RadauIIA5fd" => () -> RadauIIA5(autodiff = AutoFiniteDiff()),
    "Tsit5" => () -> Tsit5(),
    "Vern7" => () -> Vern7(),
    "Rodas5P" => () -> Rodas5P(),
    "FBDF" => () -> FBDF(),
)

function json_list(v)
    return "[" * join((isfinite(x) ? repr(Float64(x)) : "null" for x in v), ",") * "]"
end

function main(args)
    alg_name, model_path, input_path = args[1], args[2], args[3]
    t_end, rtol, atol = parse.(Float64, args[4:6])
    samples = parse(Int, args[7])
    budget = parse(Float64, args[8])
    nmax = parse(Int, args[9])
    n_gate = parse(Int, args[10])

    t0 = time()
    Base.include(@__MODULE__, model_path)
    include_s = time() - t0

    vals = parse.(Float64, split(read(input_path, String)))
    n, np = Int(vals[1]), Int(vals[2])
    y0 = vals[3:(2 + n)]
    pars = np == 0 ? zeros(1) : vals[(3 + n):(2 + n + np)]
    gate = reshape(vals[(3 + n + np):end], 1 + 2n, n_gate)
    f! = Base.invokelatest(() -> rhs!)
    return Base.invokelatest(run_case, f!, alg_name, y0, pars, gate, n, t_end, rtol, atol, samples, budget, nmax, include_s)
end

function run_case(f!, alg_name, y0, pars, gate, n, t_end, rtol, atol, samples, budget, nmax, include_s)
    worst = 0.0
    got = zeros(n)
    for j in axes(gate, 2)
        f!(got, gate[2:(1 + n), j], pars, gate[1, j])
        for i in 1:n
            ref = gate[1 + n + i, j]
            isfinite(ref) || continue
            worst = max(worst, abs(got[i] - ref) / (abs(ref) + 1e-12))
        end
    end

    calls = Ref(0)
    function counted!(dy, y, p, t)
        calls[] += 1
        f!(dy, y, p, t)
    end
    alg = ALGS[alg_name]()
    prob = ODEProblem{true}(f!, y0, (0.0, t_end), pars)
    # `solve` hands LSODA.jl a non-nothing callback, which it rejects, so it is entered directly.
    go(pr) = alg_name == "lsoda" ?
        SciMLBase.__solve(pr, alg; reltol = rtol, abstol = atol, save_everystep = true, maxiters = nmax) :
        solve(pr, alg; reltol = rtol, abstol = atol, save_everystep = true, dense = false, maxiters = nmax)
    t0 = time()
    sol = go(prob)
    first_solve_s = time() - t0
    ok = SciMLBase.successful_retcode(sol)
    retcode = string(sol.retcode)
    if !ok
        println("{\"ok\":false,\"retcode\":\"$retcode\",\"rhs_gate\":$(worst),\"setup\":{},\"samples_s\":[],\"batch\":0,\"n_steps\":0,\"nfev\":0,\"njev\":0,\"rhs_ns\":0,\"peak_rss_kb\":0,\"alloc_bytes\":0,\"gc_share\":0,\"y_end\":[]}")
        return
    end
    go(prob)
    t0 = time()
    go(prob)
    single = time() - t0
    batch = single >= 0.005 ? 1 : floor(Int, 0.005 / max(single, 1e-7)) + 1
    GC.gc()
    res = Float64[]
    gc_s = 0.0
    total_s = 0.0
    started = time()
    for i in 1:samples
        i > 3 && time() - started > budget && break
        stats = @timed for _ in 1:batch
            go(prob)
        end
        push!(res, stats.time / batch)
        gc_s += stats.gctime
        total_s += stats.time
    end
    alloc = @allocated go(prob)
    sol = go(prob)

    calls[] = 0
    counted_prob = ODEProblem{true}(counted!, y0, (0.0, t_end), pars)
    go(counted_prob)
    nfev = calls[]

    dy = zeros(n)
    t0 = time_ns()
    for _ in 1:2_000_000
        f!(dy, y0, pars, 0.0)
    end
    rhs_ns = (time_ns() - t0) / 2_000_000
    njev = try
        Int(sol.stats.njacs)
    catch
        0
    end
    println(
        "{\"ok\":true,\"retcode\":\"$retcode\",\"rhs_gate\":$(worst),",
        "\"setup\":{\"load_packages_s\":$(LOAD_S),\"include_model_s\":$(include_s),\"first_solve_s\":$(first_solve_s)},",
        "\"samples_s\":$(json_list(res)),\"batch\":$batch,\"n_steps\":$(length(sol.t)),\"nfev\":$nfev,\"njev\":$njev,",
        "\"rhs_ns\":$rhs_ns,\"peak_rss_kb\":$(Sys.maxrss() ÷ 1024),\"alloc_bytes\":$alloc,\"gc_share\":$(gc_s / total_s),",
        "\"y_end\":$(json_list(sol.u[end]))}",
    )
end

main(ARGS)
