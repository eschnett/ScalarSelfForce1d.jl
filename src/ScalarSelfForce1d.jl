module ScalarSelfForce1d

using CairoMakie
using DiffEqCallbacks
using FastGaussQuadrature
using ForwardDiff
using HDF5
using LaTeXStrings
using LinearAlgebra
using Memoize
using NonlinearSolve
using OrdinaryDiffEq
using PrettyTables
using Printf
using ProgressMeter
# using QuadGK
using SixelTerm

walltime() = time_ns() / 1.0e+9

# Setup

const T = Float64
# const L::T = 1

bitsign(b::Bool) = b ? -1 : +1
bitsign(n::Integer) = bitsign(isodd(n))
chop(x) = ifelse(abs(x) < sqrt(eps(typeof(x))), zero(x), x)

# Quadrature

const Nmax = 3200
const nodes, weights = gausslegendre(Nmax)

# @inline function quad(f::F, xmin, xmax) where {F}
#     integral = 0.0
#     ax = (xmin+xmax)/2
#     dx = (xmax-xmin)/2
#     @inbounds for (t, w) in zip(nodes, weights)
#         x = ax + dx * t
#         integral += w * f(x)
#     end
#     dx * integral
# end
@inline function quad(f::F, xmin, xmax) where {F}
    integral = 0.0
    ax = (xmin+xmax)/2
    dx = (xmax-xmin)/2
    @inbounds @simd for n in 1:Nmax
        x = ax + dx * nodes[n]
        integral += weights[n] * (Base.@assume_effects :foldable f(x))
    end
    dx * integral
end
# @generated function quad(f, xmin, xmax)
#     quote
#         integral = 0.0
#         ax = (xmin+xmax)/2
#         dx = (xmax-xmin)/2
#         @inbounds for (t, w) in zip(nodes, weights)
#             x = ax + dx * t
#             integral += w * f(x)
#         end
#         dx * integral
#     end
# end
@assert quad(x -> 0, 0, 1) ≈ 0
@assert quad(x -> 1, 0, 1) ≈ 1
@assert quad(x -> x, 0, 1) ≈ 1/2
@assert quad(x -> x^2, 0, 1) ≈ 1/3
@assert quad(x -> x^3, 0, 1) ≈ 1/4

# Chebyshev

@static if false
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
            cs[n + 1] = let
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
            cs[n + 1] = let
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
end

# Sine

@inline ns(N) = 1:N
# @inline xs(N) = LinRange(-1+1/N, +1-1/N, N)

@inline sine(n, x) = sinpi(n * (x+1) / 2)
# @inline function sine(n, x)
#     q = n * (x+1) / 2
#     @assert isfinite(q)
#     sinpi(q)
# end
@inline dsine(n, x) = pi/2 * n * cospi(n * (x+1) / 2)

@inline function sineproj(f, n, xmin, xmax)
    #TODO TRY FOURIER QUAD?
    integral = quad(x -> sine(n, x) * f(x), xmin, xmax)
    integral
end
@inline function sineproj(f, n, xmin, xmax, xsplit)
    integral1 = quad(x -> sine(n, x) * f(x), xmin, xsplit)
    integral2 = quad(x -> sine(n, x) * f(x), xsplit, xmax)
    integral = integral1 + integral2
    integral
end

export sineexpand
@inline function sineexpand!(f, cs, xmin, xmax)
    N = length(cs)
    @inbounds for n in ns(N)
        # cs[n] = sineproj(f, n, xmin, xmax)
        cs[n] = let
            integral = quad(x -> sine(n, x) * f(x), xmin, xmax)
            integral
        end
    end
    cs
end
@inline function sineexpand!(f, cs, xmin, xmax, xsplit)
    N = length(cs)
    @inbounds for n in ns(N)
        # cs[n] = sineproj(f, n, xmin, xmax, xsplit)
        cs[n] = let
            integral1 = quad(x -> sine(n, x) * f(x), xmin, xsplit)
            integral2 = quad(x -> sine(n, x) * f(x), xsplit, xmax)
            integral = integral1 + integral2
            integral
        end
    end
    cs
end
sineexpand(f, N, xmin, xmax) = sineexpand!(f, zeros(T, N), xmin, xmax)
sineexpand(f, N, xmin, xmax, xsplit) = sineexpand!(f, zeros(T, N), xmin, xmax, xsplit)

export sineeval, dsineeval
sineeval(cs, x) = sum(c * sine(n, x) for (n, c) in enumerate(cs))
dsineeval(cs, x) = sum(c * dsine(n, x) for (n, c) in enumerate(cs))

@memoize D2(N) = Diagonal([-(pi/2 * n)^2 for n in ns(N)])

# Scalar

# const Q::T = 1
# const M0::T = 1

export Params
struct Params{T}
    Q::T                        # Q = 1
    M0::T                       # M0 = 1
    P::T
    A::T                        # A = P/10
    L::T                        # L = 1
    N::Int
end
Params{T}(args) where {T} = Params{T}(args.Q, args.M0, args.P, args.A, args.L, args.N)

export State
mutable struct State{T,VT}
    t::T
    z::T
    zdot::T
    phif::VT                    # coefficients, not collocation values
    phifdot::VT
end
function State{T}(params::Params{T}, t::Real, z::Real, zdot::Real, phif::VT, phifdot::VT) where {T,VT}
    State{T,VT}(t, z, zdot, phif, phifdot)
end
State{T}(params::Params{T}) where {T} = State{T}(params, 0, 0, 0, zeros(T, params.N), zeros(T, params.N))

export Temps
struct Temps{T}
    tmp_phif::Vector{T}
    tmp_phifdot::Vector{T}
    dz_phip1::Vector{T}
    dzdot_phip1::Vector{T}
    dzdot_phipdot1::Vector{T}
end
function Temps{T}(params::Params{T}) where {T}
    Temps{T}(zeros(T, params.N), zeros(T, params.N), zeros(T, params.N), zeros(T, params.N), zeros(T, params.N))
end

function output(filename::AbstractString, params::Params{T}, state::State{T}) where {T}
    println("Writing file $(filename)...")
    h5open(filename, "w") do file
        HDF5.attributes(file)["Q"] = params.Q
        HDF5.attributes(file)["M0"] = params.M0
        HDF5.attributes(file)["P"] = params.P
        HDF5.attributes(file)["A"] = params.A
        HDF5.attributes(file)["L"] = params.L
        HDF5.attributes(file)["N"] = params.N

        file["t"] = T[state.t]
        file["z"] = T[state.z]
        file["ż"] = T[state.zdot]
        file["ϕ"] = reshape(state.phif, :, 1)
        file["ϕ̇"] = reshape(state.phifdot, :, 1)
    end
    println("Done.")
end

function output(filename::AbstractString, params::Params{T}, states, times::AbstractVector{T}) where {T}
    println("Writing file $(filename)...")

    n = length(times)
    t0 = times[begin]
    state0 = states(t0)
    zs = zeros(T, n)
    zdots = zeros(T, n)
    phifs = zeros(T, length(state0.phif), n)
    phifdots = zeros(T, length(state0.phif), n)
    for (i, t) in enumerate(times)
        # state = v2s(states(t), t)
        # This assumes a fixed time step size
        state = v2s(params, states.sol[i], t)
        zs[i] = state.z
        zdots[i] = state.zdot
        phifs[:, i] .= state.phif
        phifdots[:, i] .= state.phifdot
    end

    h5open(filename, "w") do file
        HDF5.attributes(file)["Q"] = params.Q
        HDF5.attributes(file)["M0"] = params.M0
        HDF5.attributes(file)["P"] = params.P
        HDF5.attributes(file)["A"] = params.A
        HDF5.attributes(file)["L"] = params.L
        HDF5.attributes(file)["N"] = params.N

        file["t"] = collect(times)
        file["z"] = zs
        file["ż"] = zdots
        file["ϕ"] = phifs
        file["ϕ̇"] = phifdots
    end

    println("Done.")
end

# const P::T = 1/40

# A gradient of (2π/P)^2 x gives a period of P
potential(P, t, x) = (2pi/P)^2 * x^2/2
#GOOD potential(t, x) = (2pi/P)^2 * x * A * sinpi(2 * t / P)
#GOOD potential(t, x) = 2 * t / P < 1/2 ? (2pi/P)^2 * x * A * sinpi(2 * t / P) : 0
# dpotential(P, t, x) = ForwardDiff.derivative(x -> potential(P, t, x), x)
dpotential(P, t, x) = (2pi/P)^2 * x

@inline phip0(Q, y) = Q * abs(y)/2
@inline phipdot0(Q, y) = 0.0

@inline function phip(Q, z, zdot, x)
    #TODO gamma = 1 / sqrt(1 - zdot^2)
    gamma = 1
    y = gamma * (x - z)
    return gamma * phip0(Q, y)
end
# @inline dz_phip(Q, z, zdot, x) = ForwardDiff.derivative(z -> phip(Q, z, zdot, x), z)
# @inline dzdot_phip(Q, z, zdot, x) = ForwardDiff.derivative(zdot -> phip(Q, z, zdot, x), zdot)
@inline dz_phip(Q, z, zdot, x) = -Q/2 * sign(x - z)
@inline dzdot_phip(Q, z, zdot, x) = zero(x)

@inline phipdot(Q, z, zdot, x) = -Q/2 * zdot * sign(x - z)
# @inline dz_phipdot(Q, z, zdot, x) = ForwardDiff.derivative(z -> phipdot(Q, z, zdot, x), z)
# @inline dzdot_phipdot(Q, z, zdot, x) = ForwardDiff.derivative(zdot -> phipdot(Q, z, zdot, x), zdot)
@inline dz_phipdot(Q, z, zdot, x) = NaN # Dirac delta   # unused
@inline dzdot_phipdot(Q, z, zdot, x) = -Q/2 * sign(x - z)

export phip
function phip(params::Params, state::State, x)
    z = state.z
    zdot = state.zdot
    return phip(params.Q, state.z, zdot, x)
end

export phipdot
function phipdot(params::Params, state::State, x)
    z = state.z
    zdot = state.zdot
    return phipdot(params.Q, state.z, zdot, x)
end

function init!(params::Params{T}, state::State{T}) where {T}
    P = params.P
    A = params.A
    L = params.L
    state.t = 0
    state.z = A
    state.zdot = 0
    # state.z = 0
    # state.zdot = 2pi / P * A
    state.phif .= 0
    # phif .= [chebproj(x -> sinpi(4*x), n, -L, +L) for n in ns]
    state.phifdot .= 0
    return state
end
init(params::Params{T}) where {T} = init!(params, State{T}(params))

export analytic
function analytic!(state::State{T}, params::Params{T}, t::T) where {T}
    P = params.P
    A = params.A
    L = params.L
    state.z = A * cospi(2 * t / P)
    state.zdot = -2pi / P * A * sinpi(2 * t / P)
    # state.z = A * sinpi(2 * t / P)
    # state.zdot = 2pi / P * A * cospi(2 * t / P)
    state.phif .= 0
    # phif .= [chebproj(x -> sinpi(4*x), n, -L, +L) for n in ns]
    state.phifdot .= 0
    return state
end
analytic(params::Params{T}, t::T) where {T} = analytic!(State{T}(params), params, t)

export liénard_wiechert
function liénard_wiechert(params::Params{T}, t0::T, x0::T) where {T}
    P = params.P
    A = params.A
    L = params.L

    z(t) = A * cospi(2 * t / P)
    zdot(t) = -2pi / P * A * sinpi(2 * t / P)
    # z(t) = A * sinpi(2 * t / P)
    # zdot(t) = 2pi / P * A * cospi(2 * t / P)

    # We are sending a null ray backwards in time.
    # x(t) is the x-position of the null ray at time t:
    x(t) = ifelse(x0 >= 0, x0 + (t - t0), x0 - (t - t0))
    # f(t) is the distance to the particle at time t:
    f(t, p) = x(t) - z(t)
    prob = IntervalNonlinearProblem(f, (-1.0, +1.0))
    sol = solve(prob)

    t = sol.u

    return (z=z(t), zdot=zdot(t))
end

# Expects rhs.{N,t} to be valid
function rhs_particle!(rhs::State{T}, params::Params{T}, state::State{T}) where {T}
    Q = params.Q
    M0 = params.M0
    P = params.P
    N = params.N
    t = state.t
    z = state.z
    zdot = state.zdot
    phif = state.phif
    phifdot = state.phifdot

    # u^a = gamma [1; zdot]
    #TODO gamma = 1 / sqrt(1 - zdot^2)
    gamma = 1
    #TODO M = M0 + Q * sineeval(phif, z)
    M = M0

    dot_phif = sineeval(phifdot, z)
    grad_phif = dsineeval(phif, z)
    grad_pot = dpotential(P, t, z)
    # Smooth the particle's acceleration
    #TODO Δz = (xs(N)[end] - xs(N)[begin]) / N / 10
    #TODO dot_phif = sum(sineeval(phifdot, z + i*Δz) for i in -4:+4) / 9
    #TODO grad_phif = sum(dsineeval(phif, z + i*Δz) for i in -4:+4) / 9
    #TODO grad_pot = sum(dpotential(P, t, z + i*Δz) for i in -4:+4) / 9

    dtz = zdot
    #TODO dtzdot = - Q/(gamma^4*M) * gamma^2 * (zdot^2 * dot_phif + (grad_phif + grad_pot))
    #TODO dtzdot = - Q/M * (grad_pot + grad_phif)
    dtzdot = - Q/M * (grad_pot + grad_phif)

    rhs.z = dtz
    rhs.zdot = dtzdot

    return rhs
end
function rhs_particle(params::Params{T}, state::State{T}) where {T}
    rhs = State{T}(params)
    rhs_particle!(rhs, params, state)
    rhs.z, rhs.zdot
end

# Expects rhs.{N,t,z,zdot} to be valid
function rhs_field!(rhs::State{T}, params::Params{T}, state::State{T}, temps::Temps{T}) where {T}
    Q = params.Q
    L = params.L
    N = params.N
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
    dzdot_phipdot1 = temps.dzdot_phipdot1

    copy!(dtphif, phifdot)
    mul!(dtphifdot, D2(N), phif)

    if false
        dz_phipdot1 = sineexpand(x -> dz_phipdot(z, zdot, x), N, -L, +L, z)
        dzdot_phipdot1 = sineexpand(x -> dzdot_phipdot(z, zdot, x), N, -L, +L, z)
        # Why is the first term `dz_phipdot1 * dtz` zero?
        dtphipdot = dz_phipdot1 * dtz + dzdot_phipdot1 * dtzdot
        dtphifdot .-= dtphipdot
    elseif false
        # We expand the particle field into its modes to filter it
        sineexpand!(x -> dz_phip(Q, z, zdot, x), dz_phip1, -L, +L, z)
        sineexpand!(x -> dzdot_phip(Q, z, zdot, x), dzdot_phip1, -L, +L, z)
        for n in 1:N
            dtphif[n] -= dz_phip1[n] * dtz + dzdot_phip1[n] * dtzdot
        end
    else
        # We expand the particle field into its modes to filter it
        #zero sineexpand!(x -> dzdot_phip(Q, z, zdot, x), dzdot_phip1, -L, +L, z)
        sineexpand!(x -> dzdot_phipdot(Q, z, zdot, x), dzdot_phipdot1, -L, +L, z)
        for n in 1:N
            # dtphif[n]    -= dzdot_phip1[n]    * dtz + dzdot_phip1[n]    * dtzdot
            # dtphifdot[n] -= dzdot_phipdot1[n] * dtz + dzdot_phipdot1[n] * dtzdot
            #zero dtphif[n] -= dzdot_phip1[n] * dtzdot
            dtphifdot[n] -= dzdot_phipdot1[n] * dtzdot
        end
    end

    # mul!(rhs.phif, BC(N), dtphif)
    # mul!(rhs.phifdot, BC(N), dtphifdot)
    copy!(rhs.phif, dtphif)
    copy!(rhs.phifdot, dtphifdot)

    return rhs
end

function rhs!(dtstate::State{T}, params::Params{T}, state::State{T}, temps::Temps{T}) where {T}
    dtstate.t = state.t
    rhs_particle!(dtstate, params, state)
    rhs_field!(dtstate, params, state, temps)
    return dtstate
    # dtz, dtzdot = rhs_particle(state)
    # dtphif, dtphifdot = rhs_field(state)
    # res = State{T}(params.N, state.t, dtz, dtzdot, dtphif, dtphifdot)
    # return res::State{T}
end
rhs(params::Params{T}, state::State{T}) where {T} = rhs!(State{T}(params), params, state, Temps{T}(params))

export energy
function energy(params::Params{T}, state::State{T}, temps::Temps{T}) where {T}
    Q = params.Q
    L = params.L
    N = params.N

    z = state.z
    zdot = state.zdot

    # uninitialized arrays
    cphip = temps.tmp_phif
    # phifdot1 = temps.tmp_phifdot
    dz_phip1 = temps.dz_phip1
    dzdot_phip1 = temps.dzdot_phip1

    # # cphip = sineexpand(x -> phip(Q, z, zdot, x), N, -L, +L, z)
    # sineexpand!(x -> phip(Q, z, zdot, x), cphip, -L, +L, z)
    # cphi = state.phif + 0 * cphip
    cphi = state.phif
    dphi(x) = dsineeval(cphi, x)

    dtz, dtzdot = rhs_particle(params, state)
    # # dz_phip1 = sineexpand(x -> dz_phip(Q, z, zdot, x), N, -L, +L, z)
    # # dzdot_phip1 = sineexpand(x -> dzdot_phip(Q, z, zdot, x), N, -L, +L, z)
    # sineexpand!(x -> dz_phip(Q, z, zdot, x), dz_phip1, -L, +L, z)
    # sineexpand!(x -> dzdot_phip(Q, z, zdot, x), dzdot_phip1, -L, +L, z)
    # cphipdot = dz_phip1 * dtz + dzdot_phip1 * dtzdot
    # cphidot = state.phifdot + 0 * cphipdot
    cphidot = state.phifdot
    phidot(x) = sineeval(cphidot, x)

    eps(x) = 1/2 * phidot(x)^2 + 1/2 * dphi(x)^2
    return eps

    xplit = z
    I1, E1 = phi_2 = quadgk(eps, xmin, xsplit)
    I2, E2 = phi_2 = quadgk(eps, xmin, xsplit)
    I = I1 + I2

    # TODO: Smooth the density?
    rho_phi = Q * sineeval(state.phif, z)

    # E = 1/2 dtphi^2 + 1/2 (grad phi)^2 - rho phi
    energy = I - rho_phi

    return energy
end

function s2v(params::Params{T}, state::State{T}) where {T}
    return [state.z; state.zdot; state.phif; state.phifdot]::Vector{T}
end
function v2s(params::Params{T}, vec::Vector{T}, t::T) where {T}
    @assert length(vec) >= 2
    @assert (length(vec) - 2) % 2 == 0
    N = (length(vec) - 2) ÷ 2
    z = vec[1]
    zdot = vec[2]
    phif = vec[3:(3 + N - 1)]
    phifdot = vec[(3 + N):(3 + 2N - 1)]
    @assert length(vec) == 3+2N-1
    return State{T}(params, t, z, zdot, phif, phifdot)
end
function v2s_ref(params::Params{T}, vec::Vector{T}, t::T) where {T}
    @assert length(vec) >= 2
    @assert (length(vec) - 2) % 2 == 0
    N = (length(vec) - 2) ÷ 2
    z = vec[1]
    zdot = vec[2]
    phif = @view vec[3:(3 + N - 1)]
    phifdot = @view vec[(3 + N):(3 + 2N - 1)]
    @assert length(vec) == 3+2N-1
    return State{T}(params, t, z, zdot, phif, phifdot)
end

vrhs(vec, p, t) = s2v(p.params, rhs(p, v2s(p.params, vec, t)))
function vrhs!(dtvec, vec, p, t)
    @assert typeof(dtvec) == typeof(vec)
    @assert length(dtvec) == length(vec)
    state = v2s_ref(p.params, vec, t)
    dtstate = v2s_ref(p.params, dtvec, t)
    rhs!(dtstate, p.params, state, p.temps)
    dtvec[1] = dtstate.z
    dtvec[2] = dtstate.zdot
    dtvec
end

export evolve
function evolve(params::Params{T}) where {T}
    Q = params.Q
    P = params.P
    A = params.A
    L = params.L
    N = params.N

    println("Evolving P=$(P) A=$(A) N=$(N)")

    state = init(params)
    temps = Temps{T}(params)
    p = (; params, temps)
    u0 = s2v(params, state)

    dx = 2L/N
    dt = dx

    t0, t1 = 0.0, 0.4
    tspan = (t0, t1)
    prob = ODEProblem(vrhs!, u0, tspan, p)

    # sol = solve(prob, Tsit5(); abstol=1e-12)

    p = Progress(10^9; dt=1.0)
    # integrator = OrdinaryDiffEq.init(prob, Tsit5(); abstol=1e-12)
    integrator = OrdinaryDiffEq.init(prob, Vern9(); adaptive=false, dt=dt)
    for i in integrator
        # t0, t1 = integrator.sol.prob.tspan
        ProgressMeter.update!(p, round(Int, i.t / (t1-t0) * 10^9); showvalues=[(:iter, integrator.iter), (:t, integrator.t)])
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

    output("ssf1d-P$(P)-A$(A)-N$(N).h5", params, t -> v2s(params, sol(t), t), t0:dt:t1)

    if false
        column_labels = ["t", "z", "zdot"]
        data = [
            let
                state = v2s(params, sol(t), t)
                z = state.z
                zdot = state.zdot
                (t, z, zdot)
            end for t in LinRange(t0, t1, 101)
        ]
        data = [data[i][j] for i in 1:length(data), j in 1:length(data[1])]
        pretty_table((@view data[begin:2:end, :]); alignment=:l, column_labels=column_labels)

        fig = Figure(; size=(800, 500))

        ax = Axis(fig[1, 1]; aspect=2L/(t1-t0), title="Particle position", xlabel=L"z", ylabel=L"t")
        xlims!(ax, -L/10, +L/10)
        ylims!(ax, t0, t1)
        lines!(ax, [analytic(params, t).z for t in LinRange(t0, t1, 101)], (@view data[:, 1]))
        lines!(ax, (@view data[:, 2]), (@view data[:, 1]))
        # println("Particle position at t=$(t1): z=$(data[end,2])")

        ax = Axis(fig[1, 2]; aspect=2L/(t1-t0), title="Particle velocity", xlabel=L"ż", ylabel=L"t")
        xlims!(ax, -L, +L)
        ylims!(ax, t0, t1)
        lines!(ax, [analytic(params, t).zdot for t in LinRange(t0, t1, 101)], (@view data[:, 1]))
        lines!(ax, (@view data[:, 3]), (@view data[:, 1]))
        # println("Particle velocity at t=$(t1): zdot=$(data[end,3])")

        ax = Axis(fig[2, 1]; title="Scalar field t=$(t1)", xlabel=L"z", ylabel=L"\phi")
        xlims!(ax, -L, +L)
        ylims!(ax, -0.01, +0.01)
        Nplot = 800
        xs = LinRange(-L, +L, Nplot)
        phit = let
            sol0 = v2s(params, sol(t0), t0)
            phif0 = [sineeval(sol0.phif, x) for x in xs]
            # phip0 = [phip(Q, sol0.z, sol0.zdot, x) for x in xs]
            cphip0 = sineexpand(x -> phip(Q, sol0.z, sol0.zdot, x), N, -L, +L, sol0.z)
            phip0 = [sineeval(cphip0, x) for x in xs]
            phi0 = phif0 + phip0

            solt = v2s(params, sol(t1), t1)
            phift = [sineeval(solt.phif, x) for x in xs]
            # phipt = [phip(Q, solt.z, solt.zdot, x) for x in xs]
            cphipt = sineexpand(x -> phip(Q, solt.z, solt.zdot, x), N, -L, +L)
            phipt = [sineeval(cphipt, x) for x in xs]
            phit = phift + (phipt - phi0)
            phit
        end
        lines!(ax, xs, phit)
        #TODO lines!(ax, [analytic(params, t).zdot for t in LinRange(t0, t1, 101)], (@view data[:, 1]))

        # rowsize!(fig.layout, 1, Aspect(1, (t1-t0) / 2L))
        display(fig)

        # fig = Figure(; size=(800, 500))
        # Nplot = 800
        # xs = LinRange(-L, +L, Nplot)
        # ax = Axis(fig[1, 1]; title=L"ϕ", xlabel=L"x", ylabel=L"ϕ")
        # xlims!(ax, -L, +L)
        # # ylims!(ax, t0, t1)
        # sol0 = v2s(params, sol(t0), t0)
        # phif0 = [sineeval(sol0.phif, x) for x in xs]
        # # phip0 = [phip(Q, sol0.z, sol0.zdot, x) for x in xs]
        # cphip0 = sineexpand(x -> phip(Q, sol0.z, sol0.zdot, x), N, -L, +L, sol0.z)
        # phip0 = [sineeval(cphip0, x) for x in xs]
        # phi0 = phif0 + phip0
        # for t in range(t0, t1; length=5)
        #     solt = v2s(params, sol(t), t)
        #     phift = [sineeval(solt.phif, x) for x in xs]
        #     # phipt = [phip(Q, solt.z, solt.zdot, x) for x in xs]
        #     cphipt = sineexpand(x -> phip(Q, solt.z, solt.zdot, x), N, -L, +L)
        #     phipt = [sineeval(cphipt, x) for x in xs]
        #     phit = phift + (phipt - phi0)
        #     lines!(ax, xs, phit; label=L"t=%$t")
        # end
        # fig[1, 2] = Legend(fig, ax)
        # display(fig)

        fig = Figure(; size=(800, 500))
        Nplot = 800
        xs = LinRange(-L, +L, Nplot)
        ts = range(t0, t1; length=500)
        ax = Axis(fig[1, 1]; title=L"ϕ", xlabel=L"x", ylabel=L"t")
        xlims!(ax, -L, +L)
        ylims!(ax, t0, t1)
        sol0 = v2s(params, sol(t0), t0)
        phif0 = [sineeval(sol0.phif, x) for x in xs]
        # phip0 = [phip(Q, sol0.z, sol0.zdot, x) for x in xs]
        cphip0 = sineexpand(x -> phip(Q, sol0.z, sol0.zdot, x), N, -L, +L, sol0.z)
        phip0 = [sineeval(cphip0, x) for x in xs]
        phi0 = phif0 + phip0
        phi = Array{Float64}(undef, Nplot, length(ts))
        for (j, t) in enumerate(ts)
            solt = v2s(params, sol(t), t)
            phift = [sineeval(solt.phif, x) for x in xs]
            # phipt = [phip(Q, solt.z, solt.zdot, x) for x in xs]
            cphipt = sineexpand(x -> phip(Q, solt.z, solt.zdot, x), N, -L, +L)
            phipt = [sineeval(cphipt, x) for x in xs]
            phit = phift + (phipt - phi0)
            for (i, x) in enumerate(xs)
                phi[i, j] = phit[i]
            end
        end
        climit = max(-minimum(phi), +maximum(phi))
        hm = heatmap!(ax, xs, ts, phi; colormap=:plasma, colorrange=(-climit, +climit))
        Colorbar(fig[1, 2], hm)
        display(fig)

        fig = Figure(; size=(800, 500))
        Nplot = 800
        xs = LinRange(-L, +L, Nplot)
        ts = range(t0, t1; length=500)
        ax = Axis(fig[1, 1]; title=L"ϵ", xlabel=L"x", ylabel=L"t")
        xlims!(ax, -L, +L)
        ylims!(ax, t0, t1)
        eps0 = energy(params, v2s(params, sol(t0), t0), temps)
        eps = Array{Float64}(undef, Nplot, length(ts))
        for (j, t) in enumerate(ts)
            epst = energy(params, v2s(params, sol(t), t), temps)
            for (i, x) in enumerate(xs)
                eps[i, j] = epst(x) - eps0(x)
            end
        end
        hm = heatmap!(ax, xs, ts, eps; colormap=:plasma)
        Colorbar(fig[1, 2], hm)
        display(fig)

        # fig = Figure(; size=(800, 500))
        # Nplot = 800
        # xs = LinRange(-L, +L, Nplot)
        # ax = Axis(fig[1, 1]; title=L"ϕ", xlabel=L"x", ylabel=L"ϕ")
        # xlims!(ax, -L, +L)
        # # ylims!(ax, t0, t1)
        # for t in range(t0, t1; length=5)
        #     solt = v2s(params, sol(t), t)
        #     z = solt.z
        #     zdot = solt.zdot
        #     phi = [sineeval(solt.phif, x) + phip(Q, z, zdot, x) for x in xs]
        #     lines!(ax, xs, phi)
        # end
        # display(fig)

    end

    nothing
end

function main()
    # z = 0.0
    # zdot = 0.5
    # xs = LinRange(-L, +L, 11)
    # println("x   phip")
    # for x in xs
    #     println(x, "   ", phip(Q, z, zdot, x))
    # end
    # println("x   dz_phip")
    # for x in xs
    #     println(x, "   ", dz_phip(Q, z, zdot, x))
    # end
    # println("x   dzdot_phip")
    # for x in xs
    #     println(x, "   ", dzdot_phip(Q, z, zdot, x))
    # end

    fig = Figure(; size=(800, 500))

    N = 21
    z = 0.0

    for (row, zdot) in enumerate([0.0, 0.5])
        ax = Axis(fig[row, 1]; title="ϕₚ z=$z ż=$zdot", xlabel="x", ylabel="ϕ")
        xlims!(ax, -L, +L)
        ylims!(ax, -1.0, +1.0)
        fs = [phip(Q, z, zdot, x) for x in xs]
        cs = sineexpand(x -> phip(Q, z, zdot, x), N, -L, +L, z)
        fs′ = [sineeval(cs, x) for x in xs]
        lines!(ax, xs, fs)
        lines!(ax, xs, fs′)
        # lines!(ax, xs, fs′ - fs)

        ax = Axis(fig[row, 2]; title="δϕₚ/δz z=$z", xlabel="x", ylabel="ϕ")
        xlims!(ax, -L, +L)
        ylims!(ax, -1.0, +1.0)
        fs = [dz_phip(Q, z, zdot, x) for x in xs]
        cs = sineexpand(x -> dz_phip(Q, z, zdot, x), N, -L, +L, z)
        fs′ = [sineeval(cs, x) for x in xs]
        lines!(ax, xs, fs)
        lines!(ax, xs, fs′)
        # lines!(ax, xs, fs′ - fs)

        ax = Axis(fig[row, 3]; title="δϕₚ/δż z=$z", xlabel="x", ylabel="ϕ")
        xlims!(ax, -L, +L)
        ylims!(ax, -1.0, +1.0)
        fs = [dzdot_phip(Q, z, zdot, x) for x in xs]
        cs = sineexpand(x -> dzdot_phip(Q, z, zdot, x), N, -L, +L, z)
        fs′ = [sineeval(cs, x) for x in xs]
        lines!(ax, xs, fs)
        lines!(ax, xs, fs′)
        # lines!(ax, xs, fs′ - fs)

    end

    display(fig)

    nothing
end

end
