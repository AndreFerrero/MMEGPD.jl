using Optim

function egpd_negloglik(theta, x)

    println("θ=$theta")
    ll = 0.0

    for i in eachindex(x)

        loglik = egpd_lpdf(x[i], theta; lpdf = true)

        if !isfinite(loglik)
            return Inf
        end

        ll += loglik

    end

    return -ll

end


function init_egpd(x; theta0 = [1.0, 1.0, 0.1])

    # Remove invalid observations
    x = filter(isfinite, x)

    # Transform initial values
    # xi = -0.5 + exp(eta[3])
    eta0 = [
        log(theta0[1]),
        log(theta0[2]),
        log(theta0[3] + 0.5)
    ]

    # Objective on transformed parameter scale
    function objective(eta)

        theta = [
            exp(eta[1]),
            exp(eta[2]),
            -0.5 + exp(eta[3])
        ]

        return egpd_negloglik(theta, x)

    end

    result = Optim.optimize(
        objective,
        eta0,
        Newton()
    )

    eta_hat = Optim.minimizer(result)

    theta_hat = [
        exp(eta_hat[1]),
        exp(eta_hat[2]),
        -0.5 + exp(eta_hat[3])
    ]

    return theta_hat

end