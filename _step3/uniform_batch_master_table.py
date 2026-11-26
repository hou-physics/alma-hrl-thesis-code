"""Master results table — Frank's required columns (meeting 2026-07-10):
RMS, flux, area of integration, S/N — plus velocity window, per-channel RMS
normalized to the 10 km/s reference width, detection tier, IR size (R90)
with provenance, and coverage class.

Sources: stage2_flux.csv (flux/σ/SN/nbeam/W), stage1_masks.csv (beam),
stage3_ir.csv (R90/coverage/band), cube headers (Δv, BMAJ/BMIN).

Output: result_v2/_uniform_batch/master_table.{csv,md}
Run: conda run -n casa_env python -u _step3/uniform_batch_master_table.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).parent))
from uniform_batch_configs import build_table          # noqa: E402
from uniform_batch_stage1 import REST_HZ               # noqa: E402
from uniform_contour_poc import channel_velocities      # noqa: E402

OUT = Path("/Volumes/HouAstro/master/result_v2/_uniform_batch")
C_KMS = 299792.458

# decisions.md 2026-11-06 (52): stage2 now writes sigma_F / SN as the
# per-source propagated values (noise_prop.py); the global x1.5
# calibration (2026-08-22) is superseded.  Kept as 1.0 so every
# downstream expression stays valid; do not reintroduce a factor.
SIGMA_CAL = 1.0


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def main():
    s1 = {r["galaxy"]: r for r in csv.DictReader(open(OUT / "stage1_masks.csv"))}
    s2 = {r["galaxy"]: r for r in csv.DictReader(open(OUT / "stage2_flux.csv"))}
    s3 = {r["galaxy"]: r for r in csv.DictReader(open(OUT / "stage3_ir.csv"))}
    cfg = {r["galaxy"]: r for r in build_table()}

    rows = []
    for g, r2 in s2.items():
        if r2.get("verdict") in ("review", "error"):
            tier = "review"
        else:
            # Tier on the CALIBRATED S/N, as the thesis does: stage2 writes the
            # nominal value, and sigma_F is scaled by SIGMA_CAL downstream.
            # Cutting on the nominal value here published 5 detections / 1
            # marginal against the thesis's 2 / 3 until 2026-08-26.
            sn = fnum(r2["SN"]) / SIGMA_CAL
            tier = ("detected" if sn >= 5 else
                    "marginal" if sn >= 3 else "upper-limit")
        # cube header: beam, and the velocity axis on the same reference
        # stage 2 used (line rest frequency at the source redshift), so the
        # channel width and the integration channel count below reproduce
        # the ones calc_flux_sn worked with (decisions 2026-09-11 (45)/(46))
        dv = bmaj = bmin = n_chan = np.nan
        try:
            hdr = fits.getheader(cfg[g]["hrl_path"])
            rest_h = REST_HZ[cfg[g]["weak_line"]] / (1.0 + float(cfg[g]["z"]))
            v_h, _ = channel_velocities(hdr, rest_h)
            dv = float(np.abs(np.median(np.diff(v_h))))
            bmaj = float(hdr["BMAJ"]) * 3600
            bmin = float(hdr["BMIN"]) * 3600
            W_i, v_cen = fnum(r2.get("W_used")), fnum(r2.get("v_cen"))
            if np.isfinite(W_i) and np.isfinite(v_cen):
                # integer channel count of the integration window exactly as
                # calc_flux_sn builds it: centre channel nearest v_cen,
                # half-width round(W/dv/2), clipped to the cube edges
                center_ch = int(np.argmin(np.abs(v_h - v_cen)))
                half = int(round(W_i / dv / 2.0))
                ch_left = max(0, center_ch - half)
                ch_right = min(len(v_h) - 1, center_ch + half)
                n_chan = ch_right - ch_left + 1
        except Exception:
            pass
        beam_area = 1.133 * bmaj * bmin if np.isfinite(bmaj) else np.nan
        nbeam = fnum(r2.get("nbeam"))
        area_asec2 = nbeam * beam_area if np.isfinite(beam_area) else np.nan
        W = fnum(r2.get("W_used"))
        F, sig, sn = fnum(r2.get("F")), fnum(r2.get("sigma_F")), fnum(r2.get("SN"))
        # per-channel RMS of the mask-integrated spectrum (Frank's "RMS at
        # that area"), native Δv and normalized to the 10 km/s reference
        # (from the white-noise sigma_F_nom: sigma_F is the propagated value
        # since decisions 2026-11-06 (52) and is not RMS * sqrt(n) * dv)
        sig_nom = fnum(r2.get("sigma_F_nom"))
        rms_chan = sig_nom / (np.sqrt(n_chan) * dv) * 1e3 \
            if np.isfinite(n_chan) and n_chan > 0 else np.nan       # mJy
        rms10 = rms_chan * np.sqrt(dv / 10.0) if np.isfinite(rms_chan) else np.nan
        # IR size + provenance
        r3 = s3.get(g, {})
        r90 = fnum(r3.get("w4_R90"))
        band = r3.get("band_used") or "w4"
        unres = str(r3.get("w4_unresolved")) == "True"
        if not np.isfinite(r90):
            ir_src = "no IR image"
        elif unres:
            ir_src = f"WISE {band.upper()} CoG — unresolved (≤ Atlas PSF)"
        else:
            ir_src = f"WISE {band.upper()} CoG (SB-truncated)"
        rows.append(dict(
            galaxy=g, line=r2.get("hrl_line", ""), tier=tier,
            F_Jykms=F, sigma_F=sig, SN=sn,
            W_kms=W, dv_native_kms=round(dv, 2) if np.isfinite(dv) else "",
            mask_area_beams=nbeam,
            mask_area_arcsec2=round(area_asec2, 1) if np.isfinite(area_asec2) else "",
            rms_chan_mJy=round(rms_chan, 3) if np.isfinite(rms_chan) else "",
            rms10_mJy=round(rms10, 3) if np.isfinite(rms10) else "",
            ir_R90_arcsec=r90 if np.isfinite(r90) else "",
            ir_size_source=ir_src,
            coverage=r3.get("coverage", ""),
        ))

    order = {"detected": 0, "marginal": 1, "upper-limit": 2, "review": 3}
    rows.sort(key=lambda r: (order.get(r["tier"], 9), -(r["SN"] or 0)))

    with open(OUT / "master_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    with open(OUT / "master_table.md", "w") as f:
        f.write("<!-- Master results table — Frank's columns (RMS, flux, "
                "integration area, S/N) + tiers + IR size w/ provenance. "
                "Distances still cz/70-provisional; luminosities not "
                "included until the literature distance table lands. -->\n\n")
        f.write("| Galaxy | Line | Tier | F [Jy km/s] | σ_F | S/N | W [km/s] "
                "| Mask [beams] | Mask [arcsec²] | RMS_chan [mJy] "
                "| RMS(10 km/s) [mJy] | IR R90 [\"] | IR size source | Coverage |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['galaxy']} | {r['line']} | {r['tier']} "
                    f"| {r['F_Jykms']} | {r['sigma_F']} | {r['SN']} "
                    f"| {r['W_kms']} | {r['mask_area_beams']} "
                    f"| {r['mask_area_arcsec2']} | {r['rms_chan_mJy']} "
                    f"| {r['rms10_mJy']} | {r['ir_R90_arcsec']} "
                    f"| {r['ir_size_source']} | {r['coverage']} |\n")
    print(f"wrote {OUT/'master_table.csv'} and .md  ({len(rows)} rows)")
    for r in rows[:8]:
        print(f"  {r['galaxy']:<17}{r['tier']:<12}F={r['F_Jykms']}"
              f"  S/N={r['SN']}  RMS10={r['rms10_mJy']} mJy")


if __name__ == "__main__":
    main()
