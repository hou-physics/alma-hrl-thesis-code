"""Single place for project locations (P4 / local-migration 2026-11-19).

ROOT     the project tree this code lives in, found from this file's own
         location (…/master_thesis/my_code/_step3/project_paths.py), so the
         tree can sit on the external drive or on the laptop unchanged.
DRIVE    the external HouAstro drive that keeps the ALMA cubes; override
         with the environment variable HRL_DRIVE_ROOT.  Cube paths inside the
         per-galaxy step3 configs are absolute drive paths and stay valid.
CACHE    small replot cache (FITS headers, IR cutouts, wave-1 config table)
         that lets every thesis figure be redrawn with the drive unplugged.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DRIVE = Path(os.environ.get("HRL_DRIVE_ROOT", "/Volumes/HouAstro/master"))
WORK_DIR = DRIVE / "master_thesis" / "work_dir"
RESULT_V2 = ROOT / "result_v2"
UB = RESULT_V2 / "_uniform_batch"
CACHE = RESULT_V2 / "_replot_cache"
THESIS = ROOT / "thesis"


def drive_mounted() -> bool:
    return WORK_DIR.exists()


def cached_header(path: str | Path, galaxy: str, kind: str):
    """FITS header of a cube: read from the cube when the drive is mounted,
    else from CACHE/headers/{galaxy}_{kind}.hdr (kind = 'strong' | 'hrl')."""
    from astropy.io import fits
    p = Path(path) if path else None
    force = os.environ.get("HRL_FORCE_CACHE") == "1"   # test: act unplugged
    if p is not None and p.exists() and not force:
        return fits.getheader(p)
    h = CACHE / "headers" / f"{galaxy}_{kind}.hdr"
    if h.exists():
        return fits.Header.fromtextfile(str(h))
    raise FileNotFoundError(
        f"{path} not reachable and no cached header {h}; plug in the drive "
        f"or run export_replot_cache.py")
