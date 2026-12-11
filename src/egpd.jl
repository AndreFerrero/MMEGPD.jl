
# EGPD with CDF:
# F(x) = H(x; sigma, xi)^kappa
# where H is the GPD CDF.
#
# Everything below is built on the functions in gpd.jl.

function egpd_cdf(x, theta; lcdf = false)

    kappa = theta[1]
    sigma = theta[2]
    xi = theta[3]

    kappa = max(kappa, 1e-12)

    out = kappa * gpd_cdf(
        x, sigma, xi;
        lcdf = true
    )

    return lcdf ? out : exp(out)

end

function egpd_lpdf(x, theta; lpdf = true)

    kappa = max(theta[1], 1e-12)
    sigma = theta[2]
    xi = theta[3]

    # Log of the GPD density
    log_h = gpd_lpdf(
        x, sigma, xi;
        lpdf = true
    )

    isinf(log_h) && return lpdf ? -Inf : 0.0

    # Log of the GPD CDF
    log_H = gpd_cdf(
        x, sigma, xi;
        lcdf = true
    )

    out = log(kappa) + log_h +
          (kappa - 1) * log_H

    return lpdf ? out : exp(out)

end

function egpd_quantile(p, theta)

    kappa = max(theta[1], 1e-12)
    sigma = theta[2]
    xi = theta[3]

    # F(x) = H(x)^kappa = p
    # H(x) = p^(1/kappa)

    h = exp(log(p) / kappa)

    return gpd_quantile(h, sigma, xi)

end

sample_egpd(theta) =
    egpd_quantile(rand(), theta)

sample_egpd(n::Integer, theta) =
    egpd_quantile.(rand(n), Ref(theta))


# ------------------------------------------------------------
# Bernstein EGPD
#
# CDF:
# F(x) = B(H(x; sigma, xi)^kappa)
#
# theta = (kappa, sigma, xi)
#
# Bernstein dependencies are in bernstein.jl.
# ------------------------------------------------------------

function egpd_cdf(x, theta, w; lcdf = false)

    kappa = max(theta[1], 1e-12)
    sigma = theta[2]
    xi = theta[3]

    # H(x; sigma, xi)^kappa
    log_H = gpd_cdf(
        x, sigma, xi;
        lcdf = true
    )

    u = exp(kappa * log_H)

    out = MMEGPD.bernstein_cdf(u, w)

    return lcdf ? log(out) : out

end

function egpd_lpdf(x, theta, w; lpdf = true)

    kappa = max(theta[1], 1e-12)
    sigma = theta[2]
    xi = theta[3]

    # Log of the underlying GPD CDF
    log_H = gpd_cdf(
        x, sigma, xi;
        lcdf = true
    )

    # Log of the underlying GPD density
    log_h = gpd_lpdf(
        x, sigma, xi;
        lpdf = true
    )

    isinf(log_h) && return lpdf ? -Inf : 0.0

    # u = H(x; sigma, xi)^kappa
    u = exp(kappa * log_H)

    # Bernstein density evaluated at u
    log_b = log(
        MMEGPD.bernstein_density(u, w)
    )

    # Chain rule:
    # f(x) = b(u) * kappa * H(x)^(kappa-1) * h(x)

    out = log_b +
          log(kappa) +
          (kappa - 1) * log_H +
          log_h

    return lpdf ? out : exp(out)

end

function egpd_quantile(p, theta, w)

    kappa = max(theta[1], 1e-12)
    sigma = theta[2]
    xi = theta[3]

    # Invert Bernstein CDF:
    # B(u) = p
    u = MMEGPD.bernstein_quantile(p, w)

    # Undo the EGPD power transformation:
    # u = H(x)^kappa
    h = exp(log(u) / kappa)

    # Invert the underlying GPD CDF
    return gpd_quantile(h, sigma, xi)

end

sample_egpd(theta, w) =
    egpd_quantile(rand(), theta, w)

sample_egpd(n::Integer, theta, w) =
    egpd_quantile.(rand(n), Ref(theta), Ref(w))
