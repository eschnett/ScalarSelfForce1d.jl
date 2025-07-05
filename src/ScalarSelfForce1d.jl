module ScalarSelfForce1d

using CairoMakie
using DiffEqCallbacks
using ForwardDiff
using LaTeXStrings
using LinearAlgebra
using Memoize
using OrdinaryDiffEq
using PrettyTables
using Printf
using ProgressMeter
using QuadGK
using SixelTerm

walltime() = time_ns() / 1.0e+9

# Setup

const T = Float64

bitsign(b::Bool) = b ? -1 : +1
bitsign(n::Integer) = bitsign(isodd(n))
chop(x) = ifelse(abs(x) < sqrt(eps(typeof(x))), zero(x), x)

# Chebyshev

const L::T = 1

@memoize ns(N) = 0:(N - 1)
@memoize xs(N) = [ifelse(n==0, -1.0, ifelse(n==N-1, +1.0, -cospi(n / (N-1)))) for n in ns(N)]

cheb(n, x) = cos(n * acos(x))
# dcheb(n, x) = n==0 ? zero(x) : n * sin(n * acos(x)) / sqrt(1 - x^2)
function dcheb(n, x)
    n==0 && return zero(x)
    x==-1 && return -1.0 * bitsign(n) * n^2
    x==+1 && return +1.0 * n^2
    u = acos(x)
    return n * sin(n * u) / sin(u)
end

function chebproj(f, n, xmin, xmax)
    integral, error = quadgk(x -> cheb(n, x) * f(x) / sqrt(1 - x^2), xmin, xmax)
    integral / ifelse(n==0, pi, pi/2)
end
function chebproj(f, n, xmin, xmax, xsplit)
    @assert xmin < xsplit < xmax
    integral1, error1 = quadgk(x -> cheb(n, x) * f(x) / sqrt(1 - x^2), xmin, xsplit)
    integral2, error2 = quadgk(x -> cheb(n, x) * f(x) / sqrt(1 - x^2), xsplit, xmax)
    integral = integral1 + integral2
    integral / ifelse(n==0, pi, pi/2)
end

chebexpand(f, N, xmin, xmax) = [chebproj(f, n, xmin, xmax) for n in ns(N)]
chebexpand(f, N, xmin, xmax, xsplit) = [chebproj(f, n, xmin, xmax, xsplit) for n in ns(N)]

chebeval(cs, x) = sum(c * cheb(n-1, x) for (n, c) in enumerate(cs))
dchebeval(cs, x) = sum(c * dcheb(n-1, x) for (n, c) in enumerate(cs))

@memoize c2f(N) = T[cheb(n, x) for x in xs(N), n in ns(N)]
@memoize f2c(N) = inv(c2f(N))

# const D = let
#     # polys = T[x^n for x in xs, n in ns ]
#     # dpolys = T[ifelse(n==0, zero(T), n*x^(n-1)) for x in xs, n in ns]
#     polys = T[cheb(n, x) for x in xs, n in ns]
#     dpolys = T[dcheb(n, x) for x in xs, n in ns]
# 
#     # D[n,m] * f2c[m,i] * polys[i,X] = f2c[n,i] * dpolys[i,Y]
#     D = (f2c' * polys) \ (f2c' * dpolys)
# 
#     D
# end
@memoize D(N) = Int[ifelse(i<j && isodd(i+j), ifelse(i==0, j, 2j), 0) for i in ns(N), j in ns(N)]
@memoize D2(N) = D(N)^2

# Project onto the interior, i.e. apply a Dirichlet boundary condition
@memoize BC(N) = f2c(N) * Diagonal([0<n<N-1 for n in ns(N)]) * c2f(N)

# Scalar

const Q = 1.0
const M0 = 1.0

struct State{T}
    N::Int
    z::T
    zdot::T
    phif::Vector{T}             # coefficients, not collocation values
    phifdot::Vector{T}
end

# A gradient of (2π/T)^2 x gives a period of T
potential(x) = (2pi*10)^2 * x^2/2
dpotential(x) = ForwardDiff.derivative(potential, x)

phip0(y) = Q * abs(y)/2
phipdot0(y) = 0.0

function phip(z, zdot, x)
    #TODO gamma = 1 / sqrt(1 - zdot^2)
    #TODO y = gamma * (x - z)
    #TODO return gamma * phip0(y)
    y = x - z
    return phip0(y)
end
phipdot(z, zdot, x) = ForwardDiff.derivative(z -> phip(z, zdot, x), z) * zdot

dz_phip(z, zdot, x) = ForwardDiff.derivative(z -> phip(z, zdot, x), z)
dzdot_phip(z, zdot, x) = ForwardDiff.derivative(zdot -> phip(z, zdot, x), zdot)
dz_phipdot(z, zdot, x) = ForwardDiff.derivative(z -> phipdot(z, zdot, x), z)
dzdot_phipdot(z, zdot, x) = ForwardDiff.derivative(zdot -> phipdot(z, zdot, x), zdot)

function phip(state::State, x)
    z = state.z
    zdot = state.zdot
    return phip(z, zdot, x)
end

function init(N::Int)
    z = 0.01
    zdot = 0
    phif = 0 * xs(N)
    # phif = [chebproj(x -> sinpi(4*x), n, -L, +L) for n in ns]
    phifdot = 0 * xs(N)
    state = State{T}(N, z, zdot, phif, phifdot)
    return state
end

function rhs_particle(state::State)
    N = state.N
    z = state.z
    zdot = state.zdot
    phif = state.phif
    phifdot = state.phifdot

    M = M0 - Q * chebeval(phif, z)
    gamma = 1 / sqrt(1 - zdot^2)
    # u^a = gamma [1; zdot]

    dot_phif = chebeval(phifdot, z)
    grad_phif = dchebeval(phif, z)
    grad_pot = dpotential(z)
    #TODO Δz = (xs(N)[end] - xs(N)[begin]) / N / 10
    #TODO dot_phif = sum(chebeval(phifdot, z + i*Δz) for i in -4:+4) / 9
    #TODO grad_phif = sum(dchebeval(phif, z + i*Δz) for i in -4:+4) / 9
    #TODO grad_pot = sum(dpotential(z + i*Δz) for i in -4:+4) / 9

    dtz = zdot
    #TODO dtzdot = - Q/(gamma*M) * gamma^2 * (zdot^2 * dot_phif + (grad_phif + grad_pot))
    dtzdot = - Q/M * grad_pot

    return dtz, dtzdot
end

function rhs_field(state::State)
    N = state.N
    z = state.z
    zdot = state.zdot
    phif = state.phif
    phifdot = state.phifdot

    dtphif = phifdot
    #TODO 
    dtphifdot = 0 * D2(N) * phif
    
    dtz, dtzdot = rhs_particle(state)
    
    # dz_phipdot1 = chebexpand(x -> dz_phipdot(z, zdot, x), N, -L, +L, z)
    # dzdot_phipdot1 = chebexpand(x -> dzdot_phipdot(z, zdot, x), N, -L, +L, z)
    # # TODO
    # # Why is the first term `dz_phipdot1 * dtz` zero?
    # dtphipdot = dz_phipdot1 * dtz + dzdot_phipdot1 * dtzdot
    # dtphifdot .-= dtphipdot
    # 
    # dtphif = dtphif
    # dtphifdot = BC(N) * dtphifdot

    dz_phip1 = chebexpand(x -> dz_phip(z, zdot, x), N, -L, +L, z)
    dzdot_phip1 = chebexpand(x -> dzdot_phip(z, zdot, x), N, -L, +L, z)
    dtphif .= -1 * (dz_phip1 * dtz + dzdot_phip1 * dtzdot)

    return dtphif, dtphifdot
end

function rhs(state::State{T}) where {T}
    dtz, dtzdot = rhs_particle(state)
    dtphif, dtphifdot = rhs_field(state)
    res = State{T}(state.N, dtz, dtzdot, dtphif, dtphifdot)
    return res::State{T}
end

function s2v(state::State{T}) where {T}
    return [state.z; state.zdot; state.phif; state.phifdot]::Vector{T}
end
function v2s(vec::Vector{T}) where {T}
    @assert length(vec) >= 2
    @assert (length(vec) - 2) % 2 == 0
    N = (length(vec) - 2) ÷ 2
    z = vec[1]
    zdot = vec[2]
    phif = vec[3:(3 + N - 1)]
    phifdot = vec[(3 + N):(3 + 2N - 1)]
    @assert length(vec) == 3+2N-1
    return State{T}(N, z, zdot, phif, phifdot)
end

vrhs(vec, p, t) = s2v(rhs(v2s(vec)))

function evolve(N::Int)
    state = init(N)
    u0 = s2v(state)

    #TODO t0, t1 = 0.0, 0.2
    t0, t1 = 0.0, 0.1
    tspan = (t0, t1)
    prob = ODEProblem(vrhs, u0, tspan)

    # sol = solve(prob, Tsit5(); abstol=1e-12)

    p = Progress(10^9; dt=1.0)
    integrator = OrdinaryDiffEq.init(prob, Tsit5(); abstol=1e-12)
    for i in integrator
        # t0, t1 = integrator.sol.prob.tspan
        update!(p, round(Int, i.t / (t1-t0) * 10^9); showvalues=[(:iter, integrator.iter), (:t, integrator.t)])
    end
    sol = integrator.sol

    # nextoutput = walltime()
    # function progress(u, t, integrator)
    #     t0, t1 = integrator.sol.prob.tspan
    #     if t == t0 || t == t1 || walltime() ≥ nextoutput
    #         iter = integrator.iter
    #         time = integrator.t
    #         nsol = norm(integrator.u, Inf)
    #         @printf("    iter=%d   time=%#.6g   ‖sol‖=%#.6g\n", iter, time, nsol)
    #         nextoutput = walltime() + 1.0
    #     end
    # end
    # 
    # sol = solve(prob, Tsit5(); abstol=1e-12, callback=FunctionCallingCallback(progress))

    header = ["t", "z", "zdot"]
    data = [
        let
            state = v2s(sol(t))
            z = state.z
            zdot = state.zdot
            (t, z, zdot)
        end for t in LinRange(t0, t1, 101)
    ]
    data = [data[i][j] for i in 1:length(data), j in 1:length(data[1])]
    pretty_table(data; alignment=:l, header=header)

    fig = Figure(; size=(800, 500))
    ax = Axis(fig[1, 1]; aspect=2L/(t1-t0), title="Particle position", xlabel=L"z", ylabel=L"t")
    xlims!(ax, -L, +L)
    ylims!(ax, t0, t1)
    lines!(ax, (@view data[:, 2]), (@view data[:, 1]))
    ax = Axis(fig[1, 2]; aspect=2L/(t1-t0), title="Particle velocity", xlabel=L"ż", ylabel=L"t")
    xlims!(ax, -L, +L)
    ylims!(ax, t0, t1)
    lines!(ax, (@view data[:, 3]), (@view data[:, 1]))
    # rowsize!(fig.layout, 1, Aspect(1, (t1-t0) / 2L))
    display(fig)

    fig = Figure(; size=(800, 500))
    Nplot = 800
    ax = Axis(fig[1, 1]; title=L"ϕ", xlabel=L"x", ylabel=L"ϕ")
    xlims!(ax, -L, +L)
    # ylims!(ax, t0, t1)
    sol0 = v2s(sol(t0))
    phif0 = [chebeval(sol0.phif, x) for x in xs(Nplot)]
    #TODO phip0 = [phip(sol0.z, sol0.zdot, x) for x in xs(Nplot)]
    cphip0 = chebexpand(x -> phip(sol0.z, sol0.zdot, x), N, -L, +L, sol0.z)
    phip0 = [chebeval(cphip0, x) for x in xs(Nplot)]
    phi0 = phif0 + phip0
    for t in range(t0, t1; length=5)
        solt = v2s(sol(t))
        phift = [chebeval(solt.phif, x) for x in xs(Nplot)]
        #TODO phipt = [phip(solt.z, solt.zdot, x) for x in xs(Nplot)]
        cphipt = chebexpand(x -> phip(solt.z, solt.zdot, x), N, -L, +L)
        phipt = [chebeval(cphipt, x) for x in xs(Nplot)]
        # TODO
        phit = phift + (phipt - phi0)
        #TODO DO WE SEE JUST THE POTENTIAL DIFFERENCE FROM THE PARTICLE POSITION?
        #TODO IS IT BECAUSE WE'RE DOING THE SECOND TIME DERIVATIVE ARE ARE MISSING THE FIRST ONE?
        #TODO IS THIS "JUST" HIGH FREQUENCY NOISE?
        lines!(ax, xs(Nplot), phit; label=L"t=%$t")
    end
    fig[1, 2] = Legend(fig, ax)
    display(fig)

    # fig = Figure(; size=(800, 500))
    # Nplot = 800
    # ax = Axis(fig[1, 1]; title=L"ϕ", xlabel=L"x", ylabel=L"ϕ")
    # xlims!(ax, -L, +L)
    # # ylims!(ax, t0, t1)
    # for t in range(t0, t1; length=5)
    #     solt = v2s(sol(t))
    #     z = solt.z
    #     zdot = solt.zdot
    #     phi = [chebeval(solt.phif, x) + phip(z, zdot, x) for x in xs(Nplot)]
    #     lines!(ax, xs(Nplot), phi)
    # end
    # display(fig)

    nothing
end

function main()
    # z = 0.0
    # zdot = 0.5
    # xs = LinRange(-L, +L, 11)
    # println("x   phip")
    # for x in xs
    #     println(x, "   ", phip(z, zdot, x))
    # end
    # println("x   dz_phip")
    # for x in xs
    #     println(x, "   ", dz_phip(z, zdot, x))
    # end
    # println("x   dzdot_phip")
    # for x in xs
    #     println(x, "   ", dzdot_phip(z, zdot, x))
    # end

    fig = Figure(; size=(800, 500))
    Nplot = 101

    N = 21
    z = 0.0

    for (row, zdot) in enumerate([0.0, 0.5])
        ax = Axis(fig[row, 1]; title="ϕₚ z=$z ż=$zdot", xlabel="x", ylabel="ϕ")
        xlims!(ax, -L, +L)
        ylims!(ax, -1.0, +1.0)
        fs = [phip(z, zdot, x) for x in xs(Nplot)]
        cs = chebexpand(x -> phip(z, zdot, x), N, -L, +L, z)
        fs′ = [chebeval(cs, x) for x in xs(Nplot)]
        lines!(ax, xs(Nplot), fs)
        lines!(ax, xs(Nplot), fs′)
        # lines!(ax, xs(Nplot), fs′ - fs)

        ax = Axis(fig[row, 2]; title="δϕₚ/δz z=$z", xlabel="x", ylabel="ϕ")
        xlims!(ax, -L, +L)
        ylims!(ax, -1.0, +1.0)
        fs = [dz_phip(z, zdot, x) for x in xs(Nplot)]
        cs = chebexpand(x -> dz_phip(z, zdot, x), N, -L, +L, z)
        fs′ = [chebeval(cs, x) for x in xs(Nplot)]
        lines!(ax, xs(Nplot), fs)
        lines!(ax, xs(Nplot), fs′)
        # lines!(ax, xs(Nplot), fs′ - fs)

        ax = Axis(fig[row, 3]; title="δϕₚ/δż z=$z", xlabel="x", ylabel="ϕ")
        xlims!(ax, -L, +L)
        ylims!(ax, -1.0, +1.0)
        fs = [dzdot_phip(z, zdot, x) for x in xs(Nplot)]
        cs = chebexpand(x -> dzdot_phip(z, zdot, x), N, -L, +L, z)
        fs′ = [chebeval(cs, x) for x in xs(Nplot)]
        lines!(ax, xs(Nplot), fs)
        lines!(ax, xs(Nplot), fs′)
        # lines!(ax, xs(Nplot), fs′ - fs)

    end

    display(fig)

    nothing
end

end
