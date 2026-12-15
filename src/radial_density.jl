function radial_density(fit; nbins = 30, npoints = 500)

    # Grid over the observed radial values
    x_grid = collect(range(
        minimum(fit.R),
        maximum(fit.R),
        length = npoints
    ))

    # Evaluate fitted density
    if fit.bernstein
        density_model = [
            MMEGPD.egpd_lpdf(x, fit.theta, fit.w; lpdf = false)
            for x in x_grid
        ]
    else
        density_model = [
            MMEGPD.egpd_lpdf(x, fit.theta; lpdf = false)
            for x in x_grid
        ]
    end

    # Histogram of empirical radial observations
    histogram(
        fit.R;
        bins = nbins,
        normalize = :pdf,
        alpha = 0.4,
        label = "Empirical density",
        xlabel = "Radial variable",
        ylabel = "Density",
        title = "Radial density",
        legend = :topright
    )

    # Overlay fitted density
    plot!(
        x_grid,
        density_model;
        linewidth = 2,
        label = "Fitted eGPD density"
    )

end