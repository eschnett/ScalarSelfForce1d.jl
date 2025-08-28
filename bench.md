# Benchmarking ScalarSelfForce1d

```sh
julia +beta --optimize --project=@.
```

```julia
using Revise, BenchmarkTools, OrdinaryDiffEq, ScalarSelfForce1d
const S = ScalarSelfForce1d;

cs = zeros(101);
# @allocated S.chebproj(S.phip0, 100, -1.0, +1.0)
# @allocated S.chebexpand!(S.phip0, cs, -1.0, +1.0)

state = S.init(101);
temps = S.Temps{Float64}(101);
vstate = S.s2v(state);
vrhs = copy(vstate);

# S.vrhs!(vrhs, vstate, temps, 0.0);
# @time S.vrhs!(vrhs, vstate, temps, 0.0);

prob = ODEProblem(S.vrhs!, vstate, (0.0,0.1), temps);
sol = solve(prob, Tsit5(); abstol=1e-12);
@time sol = solve(prob, Tsit5(); abstol=1e-12);

S.evolve(101);
@time S.evolve(101);
```
