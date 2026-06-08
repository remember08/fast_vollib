from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtr

from . import backends
from .config import get_backend
from .greeks import delta, gamma, rho, theta, vega
from .implied_volatility import fast_implied_volatility, fast_implied_volatility_black
from .models import fast_black, fast_black_scholes, fast_black_scholes_merton
from .utils.broadcast import maybe_format_data_and_broadcast, preprocess_flags
from .utils.formatting import format_greeks_output
from .utils.validation import validate_data


def get_all_greeks(
    flag,
    S,
    K,
    t,
    r,
    sigma,
    q=None,
    *,
    model="black_scholes",
    return_as="dataframe",
    dtype=None,
    backend="auto",
    return_native=False,
):
    # Single-pass: preprocess once, call backend greeks() once (avoids 5x redundant d1/d2/exp/ndtr)
    _dtype = dtype if dtype is not None else np.float64
    flag = preprocess_flags(flag)
    if model == "black_scholes_merton":
        if q is None:
            raise ValueError(
                "Must pass a `q` to black scholes merton model (annualized continuous dividend yield)."
            )
        S, K, t, r, sigma, q, flag = maybe_format_data_and_broadcast(
            S, K, t, r, sigma, q, flag, dtype=_dtype
        )
        validate_data(S, K, t, r, sigma, q)
    else:
        S, K, t, r, sigma, flag = maybe_format_data_and_broadcast(
            S, K, t, r, sigma, flag, dtype=_dtype
        )
        # validate_data(S, K, t, r, sigma)
    backend_name = get_backend(backend)
    bmod = backends.get_module(backend_name)
    data = bmod.greeks(model, flag, S, K, t, r, sigma, q=q)
    if return_native and backend_name in {"torch", "jax"}:
        return {k: bmod.to_native(v) for k, v in data.items()}
    return format_greeks_output(data, return_as)


def price_dataframe(
    df: pd.DataFrame,
    *,
    flag_col=None,
    underlying_price_col=None,
    strike_col=None,
    annualized_tte_col=None,
    riskfree_rate_col=None,
    sigma_col=None,
    price_col=None,
    dividend_col=None,
    model="black_scholes",
    inplace=False,
    dtype=None,
    backend="auto",
    return_native=False,
):
    # if flag_col is None:
    #     raise ValueError("You must specify a `flag_col` argument!")
    # if underlying_price_col is None:
    #     raise ValueError("You must specify a `underlying_price_col` argument!")
    # if strike_col is None:
    #     raise ValueError("You must specify a `strike_col` argument!")
    # if annualized_tte_col is None:
    #     raise ValueError("You must specify a `annualized_tte_col` argument!")
    # if riskfree_rate_col is None:
    #     raise ValueError("You must specify a `riskfree_rate_col` argument!")

    flag = df[flag_col]
    S = df[underlying_price_col]
    K = df[strike_col]
    t = df[annualized_tte_col]
    r = df[riskfree_rate_col]
    q = df[dividend_col] if dividend_col is not None and dividend_col in df.columns else None

    output = df if inplace else pd.DataFrame(index=df.index)

    sigma = df[sigma_col] if sigma_col is not None else None
    price = df[price_col] if price_col is not None else None

    if sigma is not None and price is None:
        if model == "black":
            priced = fast_black(
                flag,
                S,
                K,
                t,
                r,
                sigma,
                return_as="numpy",
                dtype=dtype,
                backend=backend,
                return_native=return_native,
            )
        elif model == "black_scholes":
            priced = fast_black_scholes(
                flag,
                S,
                K,
                t,
                r,
                sigma,
                return_as="numpy",
                dtype=dtype,
                backend=backend,
                return_native=return_native,
            )
        else:
            priced = fast_black_scholes_merton(
                flag,
                S,
                K,
                t,
                r,
                sigma,
                q,
                return_as="numpy",
                dtype=dtype,
                backend=backend,
                return_native=return_native,
            )
        output["Price"] = priced
        price = priced

    elif price is not None and sigma is None:
        if model == "black":
            implied = fast_implied_volatility_black(
                price,
                S,
                K,
                r,
                t,
                flag,
                return_as="numpy",
                dtype=dtype,
                backend=backend,
                return_native=return_native,
            )
        else:
            implied = fast_implied_volatility(
                price,
                S,
                K,
                t,
                r,
                flag,
                q=q,
                model=model,
                return_as="numpy",
                dtype=dtype,
                backend=backend,
                return_native=return_native,
            )
        output["IV"] = implied
        sigma = implied

    elif sigma is None and price is None:
        raise ValueError("You must specify either `sigma_col`, `price_col`, or both!")

    greeks = get_all_greeks(
        flag,
        S,
        K,
        t,
        r,
        sigma,
        q=q,
        model=model,
        return_as="dataframe",
        dtype=dtype,
        backend=backend,
        return_native=False,
    )
    for column in greeks.columns:
        output[column] = greeks[column].to_numpy()

    if inplace:
        return None
    return output


# ---------------------------------------------------------------------------
# Optimized Black-76 IV + Greeks — bypasses all validation/broadcast/backend dispatch
# ---------------------------------------------------------------------------

_SQRT2PI_INV = (2.0 * 3.141592653589793) ** -0.5
_HALLEY_ITERS = 8
_BISECT_ITERS = 30
_IV_LO = 1e-8
_IV_HI = 10.0


def _norm_pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) * _SQRT2PI_INV


def _black76_price_vec(
    is_call: np.ndarray,
    disc: float,
    F: float,
    K: np.ndarray,
    sigma: np.ndarray,
    sqrt_t: float,
    log_fk: np.ndarray,
    t: float,
) -> np.ndarray:
    """Black-76 price from sigma, with pre-computed invariants."""
    vol_term = np.maximum(sigma * sqrt_t, 1e-32)
    d1 = (log_fk + 0.5 * sigma * sigma * t) / vol_term
    d2 = d1 - sigma * sqrt_t
    cdf_d1 = ndtr(d1)
    cdf_d2 = ndtr(d2)
    discounted_spot = F * disc
    discounted_strike = K * disc
    call = discounted_spot * cdf_d1 - discounted_strike * cdf_d2
    put = discounted_strike * (1.0 - cdf_d2) - discounted_spot * (1.0 - cdf_d1)
    return np.where(is_call, call, put)


def calc_iv_greeks_black(
    is_call: np.ndarray,
    F: float,
    K: np.ndarray,
    t: float,
    r: float,
    mid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Optimized Black-76 implied volatility + Greeks.

    Bypasses all DataFrame construction, validation, broadcasting,
    preprocessing, and backend dispatch.  Model=Black-76, backend=numpy.

    Parameters
    ----------
    is_call : np.ndarray[bool], 1-D
        Pre-computed ``flag == 'C'``.
    F : float
        Underlying futures price (scalar).
    K : np.ndarray[float], 1-D
        Strike prices.
    t : float
        Annualized time to expiration (scalar).
    r : float
        Risk-free rate (scalar).
    mid : np.ndarray[float], 1-D
        Mid prices for each option, same length as K.

    Returns
    -------
    implied, delta, gamma, theta, rho, vega : tuple of np.ndarray
        All 1-D float64, same length as K.
    """
    if t <= 0:
        n = len(K)
        nan_arr = np.full(n, np.nan, dtype=np.float64)
        return nan_arr, nan_arr, nan_arr, nan_arr, nan_arr, nan_arr

    disc = float(np.exp(-r * t))
    sqrt_t = float(np.sqrt(t))
    log_fk = np.log(max(F, 1e-32) / np.maximum(K, 1e-32))

    # ---- implied volatility (Halley + bisection) ----
    # Brenner-Subrahmanyam ATM seed, floored at 0.30
    approx = mid / max(F * sqrt_t, 1e-12) * np.sqrt(2.0 * np.pi)
    sigma = np.clip(approx, 0.30, 5.0)

    ds = F * disc   # discounted spot (scalar)
    dk = K * disc   # discounted strike (array)
    half_t = 0.5 * t

    for _ in range(_HALLEY_ITERS):
        vol_term = np.maximum(sigma * sqrt_t, 1e-32)
        d1 = (log_fk + half_t * sigma * sigma) / vol_term
        d2 = d1 - sigma * sqrt_t

        cdf_d1 = ndtr(d1)
        cdf_d2 = ndtr(d2)
        call = ds * cdf_d1 - dk * cdf_d2
        put = dk * (1.0 - cdf_d2) - ds * (1.0 - cdf_d1)
        px = np.where(is_call, call, put)

        vega_raw = ds * _norm_pdf(d1) * sqrt_t
        residual = px - mid
        safe_vega = np.where(vega_raw > 1e-14, vega_raw, np.inf)
        newton_step = residual / safe_vega
        safe_sigma = np.where(sigma > 1e-8, sigma, np.inf)
        denom = 1.0 - newton_step * d1 * d2 / safe_sigma
        denom = np.where(np.abs(denom) > 0.05, denom, np.sign(denom + 1e-15) * 0.05)
        sigma = np.clip(sigma - newton_step / denom, _IV_LO, _IV_HI)

    # Bisection fallback
    px_final = _black76_price_vec(is_call, disc, F, K, sigma, sqrt_t, log_fk, t)
    underflow_stuck = (px_final == 0.0) & (mid > 0.0)
    not_converged = (np.abs(px_final - mid) > 1e-6) | underflow_stuck

    if np.any(not_converged):
        sigma_lo = np.where(not_converged, _IV_LO, sigma)
        sigma_hi = np.where(not_converged, _IV_HI, sigma)
        for _ in range(_BISECT_ITERS):
            sigma_mid = 0.5 * (sigma_lo + sigma_hi)
            px_mid = _black76_price_vec(is_call, disc, F, K, sigma_mid, sqrt_t, log_fk, t)
            mid_res = px_mid - mid
            sigma_lo = np.where(not_converged & (mid_res < 0), sigma_mid, sigma_lo)
            sigma_hi = np.where(not_converged & (mid_res >= 0), sigma_mid, sigma_hi)
        sigma = np.where(not_converged, 0.5 * (sigma_lo + sigma_hi), sigma)

    # NaN-out invalid entries
    implied = sigma.copy()
    intrinsic = disc * np.where(is_call, np.maximum(0.0, F - K), np.maximum(0.0, K - F))
    invalid = np.isnan(mid) | (mid <= 0.0) | (mid <= intrinsic)
    implied[invalid] = np.nan

    # ---- Greeks (Black-76) ----
    # Recompute d1/d2 with final sigma
    vol_term = np.maximum(sigma * sqrt_t, 1e-32)
    d1 = (log_fk + half_t * sigma * sigma) / vol_term
    d2 = d1 - sigma * sqrt_t

    pdf = _norm_pdf(d1)
    cdf_d1 = ndtr(d1)
    cdf_d2 = ndtr(d2)

    # delta: disc * N(d1) for calls, disc * (N(d1)-1) for puts
    delta = disc * np.where(is_call, cdf_d1, cdf_d1 - 1.0)

    # gamma: disc * pdf / (F * sigma * sqrt_t)
    gamma = disc * pdf / (max(F, 1e-32) * np.maximum(sigma, 1e-32) * sqrt_t)

    # vega: F * disc * pdf * sqrt_t * 0.01 (1% move convention)
    vega = ds * pdf * sqrt_t * 0.01

    # theta (1/365 scale)
    cdf_nd2 = 1.0 - cdf_d2
    cdf_nd1 = 1.0 - cdf_d1
    common_theta = -(ds * pdf * sigma) / (2.0 * sqrt_t)
    theta_call = (common_theta - r * dk * cdf_d2 + r * ds * cdf_d1) / 365.0
    theta_put = (common_theta + r * dk * cdf_nd2 - r * ds * cdf_nd1) / 365.0
    theta = np.where(is_call, theta_call, theta_put)

    # rho (0.01 scale)
    rho_call = K * t * disc * cdf_d2 * 0.01
    rho_put = -K * t * disc * cdf_nd2 * 0.01
    rho = np.where(is_call, rho_call, rho_put)

    # NaN-out greeks where IV is NaN
    delta[invalid] = np.nan
    gamma[invalid] = np.nan
    theta[invalid] = np.nan
    rho[invalid] = np.nan
    vega[invalid] = np.nan

    return implied, delta, gamma, theta, rho, vega
