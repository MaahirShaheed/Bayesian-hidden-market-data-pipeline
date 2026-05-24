import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss


def gauss_legendre_integrate(func, a, b, n=32):
    """
    Approximate the integral of func(x) from a to b using Gauss-Legendre quadrature.

    Parameters
    ----------
    func : callable
        Function to integrate.
    a : float
        Lower bound.
    b : float
        Upper bound.
    n : int
        Number of quadrature points.

    Returns
    -------
    float
        Approximate integral value.
    """
    nodes, weights = leggauss(n)

    # Transform nodes from [-1, 1] to [a, b]
    transformed_nodes = 0.5 * (b - a) * nodes + 0.5 * (a + b)

    # Transform weights
    transformed_weights = 0.5 * (b - a) * weights

    return np.sum(transformed_weights * func(transformed_nodes))


def normal_pdf(x, mu, sigma):
    """
    Normal probability density function.
    """
    return (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(
        -0.5 * ((x - mu) / sigma) ** 2
    )


def expected_value_gaussian_quadrature(payoff_func, mu, sigma, n=64, width=5):
    """
    Approximate E[g(R)] where R is assumed to follow a normal distribution.

    The integral is approximated over [mu - width*sigma, mu + width*sigma].

    Parameters
    ----------
    payoff_func : callable
        Function g(R) applied to returns.
    mu : float
        Mean return.
    sigma : float
        Standard deviation of return.
    n : int
        Number of quadrature points.
    width : float
        Number of standard deviations around the mean.

    Returns
    -------
    float
        Approximate expected value.
    """
    if sigma <= 0:
        raise ValueError("sigma must be positive.")

    a = mu - width * sigma
    b = mu + width * sigma

    integrand = lambda r: payoff_func(r) * normal_pdf(r, mu, sigma)

    return gauss_legendre_integrate(integrand, a, b, n=n)


def compute_quadrature_risk_metrics(df, return_col="Return", n=64):
    """
    Compute numerical-analysis-based risk metrics using Gaussian quadrature.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing return data.
    return_col : str
        Name of the return column.
    n : int
        Number of Gaussian quadrature points.

    Returns
    -------
    dict
        Dictionary of estimated risk/return quantities.
    """
    returns = df[return_col].dropna()

    mu = returns.mean()
    sigma = returns.std()

    expected_return = expected_value_gaussian_quadrature(
        payoff_func=lambda r: r,
        mu=mu,
        sigma=sigma,
        n=n
    )

    expected_absolute_return = expected_value_gaussian_quadrature(
        payoff_func=lambda r: np.abs(r),
        mu=mu,
        sigma=sigma,
        n=n
    )

    downside_risk = expected_value_gaussian_quadrature(
        payoff_func=lambda r: np.maximum(-r, 0),
        mu=mu,
        sigma=sigma,
        n=n
    )

    expected_squared_return = expected_value_gaussian_quadrature(
        payoff_func=lambda r: r ** 2,
        mu=mu,
        sigma=sigma,
        n=n
    )

    return {
        "mean_return_sample": mu,
        "volatility_sample": sigma,
        "expected_return_quadrature": expected_return,
        "expected_absolute_return_quadrature": expected_absolute_return,
        "downside_risk_quadrature": downside_risk,
        "expected_squared_return_quadrature": expected_squared_return,
        "quadrature_points": n
    }


if __name__ == "__main__":
    # Example usage with sample return data
    np.random.seed(42)

    sample_returns = np.random.normal(loc=0.001, scale=0.02, size=500)

    df = pd.DataFrame({
        "Return": sample_returns
    })

    metrics = compute_quadrature_risk_metrics(df)

    for key, value in metrics.items():
        print(f"{key}: {value}")
