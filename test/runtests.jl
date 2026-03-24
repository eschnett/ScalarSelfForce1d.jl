using ScalarSelfForce1d
using Test

const S = ScalarSelfForce1d

# @testset "Chebyshev" begin
#     N = 11
#     xs = S.xs(N)
#     f2c = S.f2c(N)
#     c2f = S.c2f(N)
#     D = S.D(N)
# 
#     for p in 0:(N - 1)
#         fs = [x^p for x in xs]
#         dfs_good = [ifelse(p==0, 0, p * x^(p-1)) for x in xs]
# 
#         cs = f2c * fs
#         dcs = D * cs
#         dfs = c2f * dcs
# 
#         @test dfs ≈ dfs_good atol=100*eps()
#     end
# 
#     for p in 0:(N - 1)
#         fs = [S.cheb(p, x) for x in xs]
#         dfs_good = [S.dcheb(p, x) for x in xs]
# 
#         cs = f2c * fs
#         dcs = D * cs
#         dfs = c2f * dcs
# 
#         @test dfs ≈ dfs_good atol=1000*eps()
#     end
# end
# 
# @testset "Scalar field" begin
#     N = 101
#     state = S.init(N)
#     @show state
# 
#     dtz, dtzdot = S.rhs_particle(state)
#     @show dtz dtzdot
# 
#     S.evolve(N)
# end
