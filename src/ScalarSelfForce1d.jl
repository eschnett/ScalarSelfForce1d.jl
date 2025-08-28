module ScalarSelfForce1d

using CairoMakie
using DiffEqCallbacks
using FastGaussQuadrature
using ForwardDiff
using LaTeXStrings
using LinearAlgebra
using Memoize
using OrdinaryDiffEq
using PrettyTables
using Printf
using ProgressMeter
# using QuadGK
using SixelTerm

# pkg> add SciMLBase @2.113

walltime() = time_ns() / 1.0e+9

# Setup

const T = Float64

bitsign(b::Bool) = b ? -1 : +1
bitsign(n::Integer) = bitsign(isodd(n))
chop(x) = ifelse(abs(x) < sqrt(eps(typeof(x))), zero(x), x)

# TODO:
# Use sin instead of cheb. sin requires periodicity but we don't care the boundaries are wrong anyway.
# Maybe use a Window function near the boundary to smooth things out when expanding the particle potential?

# Chebyshev

const L::T = 1

ns(N) = 0:(N - 1)
@memoize xs(N) = [ifelse(n==0, -L, ifelse(n==N-1, +L, -cospi(T(n) / (N-1)))) for n in ns(N)]

@inline cheb(n, x) = cos(n * acos(x))
# dcheb(n, x) = n==0 ? zero(x) : n * sin(n * acos(x)) / sqrt(1 - x^2)
@inline function dcheb(n, x)
    n==0 && return zero(x)
    x==-L && return -one(x) * bitsign(n) * n^2
    x==+L && return +one(x) * n^2
    u = acos(x)
    return n * sin(n * u) / sin(u)
end

const Nmax = 1001
const nodes, weights = gausslegendre(Nmax)

@inline function quad(f, xmin, xmax)
    integral = 0.0
    ax = (xmin+xmax)/2
    dx = (xmax-xmin)/2
    @inbounds for (t,w) in zip(nodes, weights)
        x = ax + dx * t
        integral += w * f(x)
    end
    dx * integral
end
@assert quad(x -> 0, 0, 1) ≈ 0
@assert quad(x -> 1, 0, 1) ≈ 1
@assert quad(x -> x, 0, 1) ≈ 1/2
@assert quad(x -> x^2, 0, 1) ≈ 1/3
@assert quad(x -> x^3, 0, 1) ≈ 1/4

@inline function chebproj(f, n, xmin, xmax)
    # integral, error = quadgk(x -> cheb(n, x) * f(x) / sqrt(1 - x^2), xmin, xmax)
    integral = quad(x -> cheb(n, x) * f(x) / sqrt(1 - x^2), xmin, xmax)
    integral / ifelse(n==0, pi, pi/2)
end
@inline function chebproj(f, n, xmin, xmax, xsplit)
    # @assert xmin < xsplit < xmax
    # integral1, error1 = quadgk(x -> cheb(n, x) * f(x) / sqrt(1 - x^2), xmin, xsplit)
    # integral2, error2 = quadgk(x -> cheb(n, x) * f(x) / sqrt(1 - x^2), xsplit, xmax)
    integral1 = quad(x -> cheb(n, x) * f(x) / sqrt(1 - x^2), xmin, xsplit)
    integral2 = quad(x -> cheb(n, x) * f(x) / sqrt(1 - x^2), xsplit, xmax)
    integral = integral1 + integral2
    integral / ifelse(n==0, pi, pi/2)
end

@inline function chebexpand!(f, cs, xmin, xmax)
    N = length(cs)
    @inbounds for n in ns(N)
        # cs[n+1] = chebproj(f, n, xmin, xmax)
        cs[n+1] = let
            integral = quad(x -> cheb(n, x) * f(x) / sqrt(1 - x^2), xmin, xmax)
            integral / ifelse(n==0, pi, pi/2)
        end
    end
    cs
end
@inline function chebexpand!(f, cs, xmin, xmax, xsplit)
    N = length(cs)
    @inbounds for n in ns(N)
        # cs[n+1] = chebproj(f, n, xmin, xmax, xsplit)
        cs[n+1] = let
            integral1 = quad(x -> cheb(n, x) * f(x) / sqrt(1 - x^2), xmin, xsplit)
            integral2 = quad(x -> cheb(n, x) * f(x) / sqrt(1 - x^2), xsplit, xmax)
            integral = integral1 + integral2
            integral / ifelse(n==0, pi, pi/2)
        end
    end
    cs
end
chebexpand(f, N, xmin, xmax) = chebexpand!(f, zeros(T, N), xmin, xmax)
chebexpand(f, N, xmin, xmax, xsplit) = chebexpand!(f, zeros(T, N), xmin, xmax, xsplit)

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

const Q::T = 1
const M0::T = 1

mutable struct State{T,VT}
    N::Int
    t::T
    z::T
    zdot::T
    phif::VT                    # coefficients, not collocation values
    phifdot::VT
end
State{T}(N::Integer, t::Real, z::Real, zdot::Real, phif::VT, phifdot::VT) where {T,VT} = State{T,VT}(N, t, z, zdot, phif, phifdot)
State{T}(N::Integer) where {T} = State{T}(N, 0, 0, 0, zeros(T, N), zeros(T, N))

struct Temps{T}
    tmp_phif::Vector{T}
    tmp_phifdot::Vector{T}
    dz_phip1::Vector{T}
    dzdot_phip1::Vector{T}
end
Temps{T}(N::Integer) where {T} = Temps{T}(zeros(T, N), zeros(T, N), zeros(T, N), zeros(T, N))

const P::T = 1/20

# A gradient of (2π/P)^2 x gives a period of P
potential(t, x) = (2pi/P)^2 * x^2/2
#GOOD potential(t, x) = (2pi/P)^2 * x * A * sinpi(2 * t / P)
#GOOD potential(t, x) = 2 * t / P < 1/2 ? (2pi/P)^2 * x * A * sinpi(2 * t / P) : 0
dpotential(t, x) = ForwardDiff.derivative(x -> potential(t, x), x)

@inline phip0(y) = Q * abs(y)/2
@inline phipdot0(y) = 0.0

@inline function phip(z, zdot, x)
    #TODO gamma = 1 / sqrt(1 - zdot^2)
    gamma = 1
    y = gamma * (x - z)
    return gamma * phip0(y)
end
@inline phipdot(z, zdot, x) = ForwardDiff.derivative(z -> phip(z, zdot, x), z) * zdot

@inline dz_phip(z, zdot, x) = ForwardDiff.derivative(z -> phip(z, zdot, x), z)
@inline dzdot_phip(z, zdot, x) = ForwardDiff.derivative(zdot -> phip(z, zdot, x), zdot)
@inline dz_phipdot(z, zdot, x) = ForwardDiff.derivative(z -> phipdot(z, zdot, x), z)
@inline dzdot_phipdot(z, zdot, x) = ForwardDiff.derivative(zdot -> phipdot(z, zdot, x), zdot)

function phip(state::State, x)
    z = state.z
    zdot = state.zdot
    return phip(z, zdot, x)
end

const A::T = 0.005

function init!(state::State{T}) where {T}
    N = state.N
    state.t = 0
    # state.z = A
    # state.zdot = 0
    state.z = 0
    state.zdot = 2pi / P * A
    state.phif .= 0
    # phif = [chebproj(x -> sinpi(4*x), n, -L, +L) for n in ns]
    state.phifdot .= 0
    return state
end
init(N::Int) = init!(State{T}(N))

function analytic!(state::State{T}, t::T) where {T}
    N = state.N
    # state.z = A * cospi(2 * t / P)
    # state.zdot = -2pi / P * A * sinpi(2 * t / P)
    state.z = A * sinpi(2 * t / P)
    state.zdot = 2pi / P * A * cospi(2 * t / P)
    state.phif .= 0
    # phif = [chebproj(x -> sinpi(4*x), n, -L, +L) for n in ns]
    state.phifdot .= 0
    return state
end
analytic(N::Int, t::T) where {T} = analytic!(State{T}(N), t)

# Expects rhs.{N,t} to be valid
function rhs_particle!(rhs::State{T}, state::State{T}) where {T}
    N = state.N
    t = state.t
    z = state.z
    zdot = state.zdot
    phif = state.phif
    phifdot = state.phifdot

    # u^a = gamma [1; zdot]
    #TODO gamma = 1 / sqrt(1 - zdot^2)
    gamma = 1
    #TODO M = M0 + Q * chebeval(phif, z)
    M = M0

    dot_phif = chebeval(phifdot, z)
    grad_phif = dchebeval(phif, z)
    grad_pot = dpotential(t, z)
    # Smooth the particle's acceleration
    #TODO Δz = (xs(N)[end] - xs(N)[begin]) / N / 10
    #TODO dot_phif = sum(chebeval(phifdot, z + i*Δz) for i in -4:+4) / 9
    #TODO grad_phif = sum(dchebeval(phif, z + i*Δz) for i in -4:+4) / 9
    #TODO grad_pot = sum(dpotential(t, z + i*Δz) for i in -4:+4) / 9

    dtz = zdot
    #TODO dtzdot = - Q/(gamma^4*M) * gamma^2 * (zdot^2 * dot_phif + (grad_phif + grad_pot))
    dtzdot = - Q/M * (grad_pot + grad_phif)

    rhs.z = dtz
    rhs.zdot = dtzdot

    return rhs
end
function rhs_particle(state::State{T}) where {T}
    rhs = State{T}(state.N)
    rhs_particle!(rhs, state)
    rhs.z, rhs.zdot
end

# Expects rhs.{N,t,z,zdot} to be valid
function rhs_field!(rhs::State{T}, state::State{T}, temps::Temps{T}) where {T}
    N = state.N
    z = state.z
    zdot = state.zdot
    phif = state.phif
    phifdot = state.phifdot
    
    # valid values
    dtz = rhs.z
    dtzdot = rhs.zdot
    
    # uninitialized arrays
    dtphif = temps.tmp_phif
    dtphifdot = temps.tmp_phifdot
    dz_phip1 = temps.dz_phip1
    dzdot_phip1 = temps.dzdot_phip1
    
    copy!(dtphif, phifdot)
    mul!(dtphifdot, D2(N), phif)

    if false
        dz_phipdot1 = chebexpand(x -> dz_phipdot(z, zdot, x), N, -L, +L, z)
        dzdot_phipdot1 = chebexpand(x -> dzdot_phipdot(z, zdot, x), N, -L, +L, z)
        # Why is the first term `dz_phipdot1 * dtz` zero?
        dtphipdot = dz_phipdot1 * dtz + dzdot_phipdot1 * dtzdot
        dtphifdot .-= dtphipdot
    else
        # We expand the particle field into its modes to filter it
        chebexpand!(x -> dz_phip(z, zdot, x), dz_phip1, -L, +L, z)
        chebexpand!(x -> dzdot_phip(z, zdot, x), dzdot_phip1, -L, +L, z)
        for n in 1:N
            dtphif[n] -= dz_phip1[n] * dtz + dzdot_phip1[n] * dtzdot
        end
    end

    mul!(rhs.phif, BC(N), dtphif)
    mul!(rhs.phifdot, BC(N), dtphifdot)

    return rhs
end

function rhs!(dtstate::State{T}, state::State{T}, temps::Temps{T}) where {T}
    dtstate.N = state.N
    dtstate.t = state.t
    rhs_particle!(dtstate, state)
    rhs_field!(dtstate, state, temps)
    return dtstate
    # dtz, dtzdot = rhs_particle(state)
    # dtphif, dtphifdot = rhs_field(state)
    # res = State{T}(state.N, state.t, dtz, dtzdot, dtphif, dtphifdot)
    # return res::State{T}
end
rhs(state::State{T}) where {T} = rhs!(State{T}(state.N), state, Temps{T}(state.N))

function energy(state::State{T}) where {T}
    #TODO
    
    cphip = chebexpand(x -> phip(state.z, state.zdot, x), state.N, -L, +L, state.z)
    cphi = state.phif + 0 * cphip
    dphi(x) = dchebeval(cphi, x)

    dtz, dtzdot = rhs_particle(state)
    dz_phip1 = chebexpand(x -> dz_phip(state.z, state.zdot, x), state.N, -L, +L, state.z)
    dzdot_phip1 = chebexpand(x -> dzdot_phip(state.z, state.zdot, x), state.N, -L, +L, state.z)
    cphipdot = dz_phip1 * dtz + dzdot_phip1 * dtzdot
    cphidot = state.phifdot + 0 * cphipdot
    phidot(x) = chebeval(cphidot, x)

    eps(x) = 1/2 * phidot(x)^2 + 1/2 * dphi(x)^2
    return eps

    xplit = state.z
    I1, E1 = phi_2 = quadgk(eps, xmin, xsplit)
    I2, E2 = phi_2 = quadgk(eps, xmin, xsplit)
    I = I1 + I2

    # TODO: Smooth the density?
    rho_phi = Q * chebeval(state.phif, state.z)

    # E = 1/2 dtphi^2 + 1/2 (grad phi)^2 - rho phi
    energy = I - rho_phi

    return energy
end

function s2v(state::State{T}) where {T}
    return [state.z; state.zdot; state.phif; state.phifdot]::Vector{T}
end
function v2s(vec::Vector{T}, t::T) where {T}
    @assert length(vec) >= 2
    @assert (length(vec) - 2) % 2 == 0
    N = (length(vec) - 2) ÷ 2
    z = vec[1]
    zdot = vec[2]
    phif = vec[3:(3 + N - 1)]
    phifdot = vec[(3 + N):(3 + 2N - 1)]
    @assert length(vec) == 3+2N-1
    return State{T}(N, t, z, zdot, phif, phifdot)
end
function v2s_ref(vec::Vector{T}, t::T) where {T}
    @assert length(vec) >= 2
    @assert (length(vec) - 2) % 2 == 0
    N = (length(vec) - 2) ÷ 2
    z = vec[1]
    zdot = vec[2]
    phif = @view vec[3:(3 + N - 1)]
    phifdot = @view vec[(3 + N):(3 + 2N - 1)]
    @assert length(vec) == 3+2N-1
    return State{T}(N, t, z, zdot, phif, phifdot)
end

vrhs(vec, p, t) = s2v(rhs(v2s(vec, t)))
function vrhs!(dtvec, vec, p, t)
    @assert typeof(dtvec) == typeof(vec)
    @assert length(dtvec) == length(vec)
    state = v2s_ref(vec, t)
    dtstate = v2s_ref(dtvec, t)
    rhs!(dtstate, state, p)
    dtvec[1] = dtstate.z
    dtvec[2] = dtstate.zdot
    dtvec
end

function evolve(N::Int)
    state = init(N)
    p = Temps{T}(N)
    u0 = s2v(state)

    t0, t1 = 0.0, 0.4
    tspan = (t0, t1)
    prob = ODEProblem(vrhs!, u0, tspan, p)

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
            state = v2s(sol(t), t)
            z = state.z
            zdot = state.zdot
            (t, z, zdot)
        end for t in LinRange(t0, t1, 101)
    ]
    data = [data[i][j] for i in 1:length(data), j in 1:length(data[1])]
    pretty_table(data; alignment=:l, header=header)

    fig = Figure(; size=(800, 500))

    ax = Axis(fig[1, 1]; aspect=2L/(t1-t0), title="Particle position", xlabel=L"z", ylabel=L"t")
    xlims!(ax, -L/10, +L/10)
    ylims!(ax, t0, t1)
    lines!(ax, [analytic(N, t).z for t in LinRange(t0, t1, 101)], (@view data[:, 1]))
    lines!(ax, (@view data[:, 2]), (@view data[:, 1]))
    # println("Particle position at t=$(t1): z=$(data[end,2])")

    ax = Axis(fig[1, 2]; aspect=2L/(t1-t0), title="Particle velocity", xlabel=L"ż", ylabel=L"t")
    xlims!(ax, -L, +L)
    ylims!(ax, t0, t1)
    lines!(ax, [analytic(N, t).zdot for t in LinRange(t0, t1, 101)], (@view data[:, 1]))
    lines!(ax, (@view data[:, 3]), (@view data[:, 1]))
    # println("Particle velocity at t=$(t1): zdot=$(data[end,3])")

    ax = Axis(fig[2, 1]; title="Scalar field t=$(t1)", xlabel=L"z", ylabel=L"\phi")
    xlims!(ax, -L, +L)
    ylims!(ax, -0.01, +0.01)
    Nplot = 800
    phit = let
        sol0 = v2s(sol(t0), t0)
        phif0 = [chebeval(sol0.phif, x) for x in xs(Nplot)]
        # phip0 = [phip(sol0.z, sol0.zdot, x) for x in xs(Nplot)]
        cphip0 = chebexpand(x -> phip(sol0.z, sol0.zdot, x), N, -L, +L, sol0.z)
        phip0 = [chebeval(cphip0, x) for x in xs(Nplot)]
        phi0 = phif0 + phip0

        solt = v2s(sol(t1), t1)
        phift = [chebeval(solt.phif, x) for x in xs(Nplot)]
        # phipt = [phip(solt.z, solt.zdot, x) for x in xs(Nplot)]
        cphipt = chebexpand(x -> phip(solt.z, solt.zdot, x), N, -L, +L)
        phipt = [chebeval(cphipt, x) for x in xs(Nplot)]
        phit = phift + (phipt - phi0)
        phit
    end
    lines!(ax, xs(Nplot), phit)
    #TODO lines!(ax, [analytic(N, t).zdot for t in LinRange(t0, t1, 101)], (@view data[:, 1]))

    # rowsize!(fig.layout, 1, Aspect(1, (t1-t0) / 2L))
    display(fig)
    

    # fig = Figure(; size=(800, 500))
    # Nplot = 800
    # ax = Axis(fig[1, 1]; title=L"ϕ", xlabel=L"x", ylabel=L"ϕ")
    # xlims!(ax, -L, +L)
    # # ylims!(ax, t0, t1)
    # sol0 = v2s(sol(t0), t0)
    # phif0 = [chebeval(sol0.phif, x) for x in xs(Nplot)]
    # # phip0 = [phip(sol0.z, sol0.zdot, x) for x in xs(Nplot)]
    # cphip0 = chebexpand(x -> phip(sol0.z, sol0.zdot, x), N, -L, +L, sol0.z)
    # phip0 = [chebeval(cphip0, x) for x in xs(Nplot)]
    # phi0 = phif0 + phip0
    # for t in range(t0, t1; length=5)
    #     solt = v2s(sol(t), t)
    #     phift = [chebeval(solt.phif, x) for x in xs(Nplot)]
    #     # phipt = [phip(solt.z, solt.zdot, x) for x in xs(Nplot)]
    #     cphipt = chebexpand(x -> phip(solt.z, solt.zdot, x), N, -L, +L)
    #     phipt = [chebeval(cphipt, x) for x in xs(Nplot)]
    #     phit = phift + (phipt - phi0)
    #     lines!(ax, xs(Nplot), phit; label=L"t=%$t")
    # end
    # fig[1, 2] = Legend(fig, ax)
    # display(fig)

    fig = Figure(; size=(800, 500))
    Nplot = 800
    ts = range(t0, t1; length=500)
    ax = Axis(fig[1, 1]; title=L"ϕ", xlabel=L"x", ylabel=L"t")
    xlims!(ax, -L, +L)
    ylims!(ax, t0, t1)
    sol0 = v2s(sol(t0), t0)
    phif0 = [chebeval(sol0.phif, x) for x in xs(Nplot)]
    # phip0 = [phip(sol0.z, sol0.zdot, x) for x in xs(Nplot)]
    cphip0 = chebexpand(x -> phip(sol0.z, sol0.zdot, x), N, -L, +L, sol0.z)
    phip0 = [chebeval(cphip0, x) for x in xs(Nplot)]
    phi0 = phif0 + phip0
    phi = Array{Float64}(undef, Nplot, length(ts))
    for (j, t) in enumerate(ts)
        solt = v2s(sol(t), t)
        phift = [chebeval(solt.phif, x) for x in xs(Nplot)]
        # phipt = [phip(solt.z, solt.zdot, x) for x in xs(Nplot)]
        cphipt = chebexpand(x -> phip(solt.z, solt.zdot, x), N, -L, +L)
        phipt = [chebeval(cphipt, x) for x in xs(Nplot)]
        phit = phift + (phipt - phi0)
        for (i, x) in enumerate(xs(Nplot))
            phi[i, j] = phit[i]
        end
    end
    climit = max(-minimum(phi), +maximum(phi))
    hm = heatmap!(ax, xs(Nplot), ts, phi; colormap=:plasma, colorrange=(-climit, +climit))
    Colorbar(fig[1, 2], hm)
    display(fig)

    fig = Figure(; size=(800, 500))
    Nplot = 800
    ts = range(t0, t1; length=500)
    ax = Axis(fig[1, 1]; title=L"ϵ", xlabel=L"x", ylabel=L"t")
    xlims!(ax, -L, +L)
    ylims!(ax, t0, t1)
    eps0 = energy(v2s(sol(t0), t0))
    eps = Array{Float64}(undef, Nplot, length(ts))
    for (j, t) in enumerate(ts)
        epst = energy(v2s(sol(t), t))
        for (i, x) in enumerate(xs(Nplot))
            eps[i, j] = epst(x) - eps0(x)
        end
    end
    hm = heatmap!(ax, xs(Nplot), ts, eps; colormap=:plasma)
    Colorbar(fig[1, 2], hm)
    display(fig)

    # fig = Figure(; size=(800, 500))
    # Nplot = 800
    # ax = Axis(fig[1, 1]; title=L"ϕ", xlabel=L"x", ylabel=L"ϕ")
    # xlims!(ax, -L, +L)
    # # ylims!(ax, t0, t1)
    # for t in range(t0, t1; length=5)
    #     solt = v2s(sol(t), t)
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
