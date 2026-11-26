"""Per-source propagated uncertainty of the frozen line-flux estimator.

decisions.md 2026-11-06 (52): replaces the global sigma_F x1.5 calibration.

The flux returned by flux.calc_flux_sn is linear in the spectrum,
    F = w . y,
w = dv on the integration window minus the first-order baseline (fitted to
the channels outside +-excl) extrapolated into the window.  Hence
    Var(F) = w^T C w,   C_ij = rms^2 * rho(|i-j|).
The nominal sigma of calc_flux_sn is rms * sqrt(n_window) * dv (white noise,
baseline fixed).  This module returns the factor
    f = sqrt(w^T R w) / (sqrt(n_window) * dv),   R_ij = rho(|i-j|),
so that sigma_F = f * sigma_nominal.  f carries two effects:
  - the baseline-extrapolation term (large when the baseline is one-sided,
    e.g. a line near the band edge);
  - channel-to-channel correlation (e.g. Hanning smoothing), with rho
    estimated from signal-free spectra (the translated apertures of stage 2)
    and truncated at K_LAGS lags.  The signal aperture's own residuals are
    not used because they can carry real structure (NGC 253).
Fallback when fewer than MIN_NULLS signal-free spectra exist: the signal
aperture's own residuals, same truncation (flagged in the output).
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

K_LAGS = 5
MIN_NULLS = 3


def channel_sets(nchan: int, center_chan: int, width_kms: float,
                 chan_width_kms: float, excl_kms: float
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """Window and baseline channel indices exactly as calc_flux_sn builds them."""
    half = int(round(width_kms / chan_width_kms / 2.0))
    win = np.arange(max(0, center_chan - half),
                    min(nchan - 1, center_chan + half) + 1)
    fh = int(round(excl_kms / chan_width_kms))
    idx = np.arange(nchan)
    base = idx[(idx < max(0, center_chan - fh))
               | (idx > min(nchan - 1, center_chan + fh))]
    return win, base


def estimator_weights(nchan: int, win: np.ndarray, base: np.ndarray,
                      chan_width_kms: float) -> np.ndarray:
    """Linear weights w with F = w . y for window sum minus linear baseline."""
    Xb = np.vstack([np.ones(len(base)), base.astype(float)]).T
    Xw = np.vstack([np.ones(len(win)), win.astype(float)]).T
    proj = Xw.sum(0) @ np.linalg.inv(Xb.T @ Xb) @ Xb.T
    w = np.zeros(nchan)
    w[win] += chan_width_kms
    w[base] -= chan_width_kms * proj
    return w


def baseline_residuals(spec: np.ndarray, base: np.ndarray):
    ok = base[np.isfinite(spec[base])]
    if len(ok) < 5:
        return None
    c = np.polyfit(ok.astype(float), spec[ok], 1)
    r = np.full(len(spec), np.nan)
    r[ok] = spec[ok] - np.polyval(c, ok)
    return r


def autocorr(residuals: Sequence[np.ndarray], kmax: int) -> np.ndarray:
    """Pooled normalised autocorrelation rho[0..kmax] over NaN-gapped series."""
    num = np.zeros(kmax + 1)
    cnt = np.zeros(kmax + 1)
    for r in residuals:
        f = np.isfinite(r)
        rr = np.where(f, r, 0.0)
        n = len(r)
        for k in range(kmax + 1):
            m = f[:n - k] & f[k:]
            num[k] += np.sum(rr[:n - k][m] * rr[k:][m])
            cnt[k] += m.sum()
    cov = num / np.maximum(cnt, 1)
    return cov / cov[0]


def noise_factor(signal: np.ndarray, nulls: Sequence[np.ndarray],
                 center_chan: int, width_kms: float, chan_width_kms: float,
                 excl_kms: float, k_lags: int = K_LAGS):
    """Return (f, info) with sigma_F = f * sigma_nominal of calc_flux_sn.

    info: dict(f_extrap, rho1, acf_source in {'nulls','signal'}, n_nulls).
    """
    n = len(signal)
    win, base = channel_sets(n, center_chan, width_kms, chan_width_kms,
                             excl_kms)
    win_f = win[np.isfinite(signal[win])]
    base_f = base[np.isfinite(signal[base])]
    w = estimator_weights(n, win_f, base_f, chan_width_kms)
    norm = np.sqrt(len(win)) * chan_width_kms
    f_extrap = float(np.linalg.norm(w) / norm)

    res_nulls = [r for r in (baseline_residuals(s, base) for s in nulls)
                 if r is not None]
    if len(res_nulls) >= MIN_NULLS:
        src, res = "nulls", res_nulls
    else:
        r0 = baseline_residuals(signal, base)
        src, res = "signal", ([r0] if r0 is not None else [])
    if not res:
        return f_extrap, dict(f_extrap=f_extrap, rho1=np.nan,
                              acf_source="none", n_nulls=len(res_nulls))
    rho = autocorr(res, k_lags)
    nz = np.nonzero(w)[0]
    lag = np.abs(nz[:, None] - nz[None, :])
    R = np.where(lag <= k_lags, rho[np.minimum(lag, k_lags)], 0.0)
    f = float(np.sqrt(max(w[nz] @ R @ w[nz], 0.0)) / norm)
    return f, dict(f_extrap=f_extrap, rho1=float(rho[1]), acf_source=src,
                   n_nulls=len(res_nulls))
