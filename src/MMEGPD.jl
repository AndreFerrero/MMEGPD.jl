module MMEGPD

# ─────────────────────────────────────────────────────────────
# Standard library — no installation required
# ─────────────────────────────────────────────────────────────
using Base.Threads


# ─────────────────────────────────────────────────────────────
# Packages — need to be installed
# ─────────────────────────────────────────────────────────────
using Random
using LinearAlgebra
using Statistics
using Distributions
using Interpolations
using BSplines
using QuadGK
using Roots
using ProgressMeter
using SpecialFunctions
using Optim
using Optimisers
using Plots
using HCubature

using ADTypes: AutoForwardDiff
import ForwardDiff

# CORE FUNCTIONS
include("delta.jl")
include("gpd.jl")
include("egpd.jl")
include("init_egpd.jl")
include("radial_qqplot.jl")
include("radial_density.jl")
include("bernstein.jl")
include("megpd_joint.jl")
include("megpd_marginal.jl")
include("as_pairs.jl")

include("sampler_markov_megpd.jl")

# SPLINES RELATED FUNCTIONS
# BASIS OBJECTS
include("BSpline_basis.jl")
include("CRSpline_basis.jl")
# SPLINE CONSTRUCTOR
include("delta_spline.jl")
# P-Splines penalties
include("penalties.jl")
# Plotting from fit object
include("plot_spline.jl")

# MODEL RELATED FUNCTIONS (PMLE, Turing)
include("markov_megpd_loglik.jl")
include("fit_mmegpd_lambda.jl")

# LAMBDA CHOICE FUNCTIONS
# Laplace approximation
include("fit_mmegpd_laplace.jl")

# Public API
export 
  as_pairs,
  gpd_cdf, gpd_lpdf, gpd_quantile, sample_gpd
  egpd_cdf, egpd_lpdf, egpd_quantile, sample_egpd,
  egpd_negloglik, init_egpd,
  bernstein_density, bernstein_cdf, softmax_weights, weights_to_logits,
  simulate_markov_megpd, multiple_megpd_chains,
  megpd_joint, megpd_marginal,
  markov_megpd_loglik, penalized_loglik,
  fit_mmegpd_lambda,
  spline_confidence_band, plot_spline,
  radial_qqplot,
  fit_mmegpd_laplace,
  delta_exp, delta08, delta_exp, build_delta_egpd_exp, get_delta,
  delta_spline

end