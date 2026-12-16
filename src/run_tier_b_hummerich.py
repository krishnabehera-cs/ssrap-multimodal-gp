"""
run_tier_b_hummerich.py
Step 5: Fetches ZTF g/r/i light curves for all 70 stars in Hummerich, Bernhard, & Paunzen
(2024, A&A 692, A231, VizieR J/A+A/692/A231 Table 1) and runs the GPU Multi-Output GP.
Zero synthetic data. Resume-safe on existing parquets.
"""
from pathlib import Path
import io
import time
import warnings
import requests
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.vizier import Vizier
from run_gp import run_star, DEVICE, DTYPE, N_PERIODS, PERIOD_GRID

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data_tier_b_h24"
RES_DIR = ROOT / "results"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)


def fetch_ztf_irsa(ra: float, dec: float, radius_deg: float = 0.00083) -> pd.DataFrame:
    url = "https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves"
    params = {
        "POS": f"CIRCLE {ra:.6f} {dec:.6f} {radius_deg:.6f}",
        "BAD_CATFLAGS_MASK": "32768",
        "FORMAT": "CSV",
    }
    try:
        r = requests.get(url, params=params, timeout=60)
        r.raise_for_status()
        if "mjd" not in r.text.lower():
            return pd.DataFrame()
        df = pd.read_csv(io.StringIO(r.text))
        if df.empty or "mjd" not in df.columns:
            return pd.DataFrame()

        df = df[(df["catflags"] == 0) & (df["magerr"] > 0) & (df["magerr"] < 0.5)].copy()
        frames = []
        for filt, grp in df.groupby("filtercode"):
            top_oid = grp["oid"].value_counts().index[0]
            sub = grp[grp["oid"] == top_oid]
            frames.append(pd.DataFrame({
                "t": sub["mjd"].to_numpy(dtype=float) - 49999.5,
                "y": sub["mag"].to_numpy(dtype=float),
                "sigma": sub["magerr"].to_numpy(dtype=float),
                "modality": f"ZTF_{filt}",
                "kind": "phot",
            }))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    except Exception as e:
        print(f"  [WARN] ZTF IRSA failed: {e}")
        return pd.DataFrame()


def load_h24_table() -> pd.DataFrame:
    viz = Vizier(columns=["*"], row_limit=-1)
    viz.VIZIER_SERVER = "vizier.cfa.harvard.edu"
    tables = viz.get_catalogs("J/A+A/692/A231")
    target_df = None
    for t in tables:
        df = t.to_pandas()
        cols_l = {c.lower(): c for c in df.columns}
        if "per" in cols_l and "gmag" in cols_l:
            target_df = df
            break
    if target_df is None:
        raise RuntimeError("Could not locate Per+Gmag table in J/A+A/692/A231")

    cols = {c.lower(): c for c in target_df.columns}
    ra_c = next(cols[k] for k in ["raj2000", "_raj2000", "ra_icrs", "ra"] if k in cols)
    de_c = next(cols[k] for k in ["dej2000", "_dej2000", "de_icrs", "dec"] if k in cols)
    p_c = cols["per"]
    name_c = next((cols[k] for k in ["id", "name", "star", "gaia", "ztf"] if k in cols), target_df.columns[0])

    rows = []
    for _, r in target_df.iterrows():
        ra_v, de_v = r[ra_c], r[de_c]
        if isinstance(ra_v, str):
            c = SkyCoord(ra_v, de_v, unit=(u.hourangle, u.deg))
            ra_deg, dec_deg = float(c.ra.deg), float(c.dec.deg)
        else:
            ra_deg, dec_deg = float(ra_v), float(de_v)
        p_val = pd.to_numeric(r[p_c], errors="coerce")
        clean_name = "H24_" + str(r[name_c]).strip().replace(" ", "_").replace("/", "_")
        rows.append({
            "name": clean_name,
            "ra": ra_deg,
            "dec": dec_deg,
            "p_lit": float(p_val) if np.isfinite(p_val) else np.nan,
            "tier": "B",
        })
    return pd.DataFrame(rows).drop_duplicates(subset=["name"]).reset_index(drop=True)


def main():
    roster = load_h24_table()
    print(f"Loaded {len(roster)} targets from Hummerich et al. (2024, J/A+A/692/A231).")

    manifest = []
    for idx, row in roster.iterrows():
        fname = DATA_DIR / f"{row['name']}.parquet"
        if fname.exists():
            df = pd.read_parquet(fname)
        else:
            df = fetch_ztf_irsa(row["ra"], row["dec"])
            if not df.empty:
                df.to_parquet(fname, index=False)
            time.sleep(0.25)

        if df.empty:
            continue
        manifest.append({**row.to_dict(), "file": str(fname), "n_rows": len(df)})
        if (idx + 1) % 10 == 0 or (idx + 1) == len(roster):
            print(f"  Ingested {idx+1}/{len(roster)} targets ({len(manifest)} non-empty)")

    man_df = pd.DataFrame(manifest)
    man_df.to_csv(ROOT / "tier_b_h24_manifest.csv", index=False)

    print(f"\nRunning GPU Multi-Output GP on {DEVICE} ({DTYPE}) for {len(man_df)} H24 stars...")
    results = [r for _, row in man_df.iterrows() if (r := run_star(row))]
    out_df = pd.DataFrame(results)
    out_csv = RES_DIR / "tier_b_hummerich_summary.csv"
    out_df.to_csv(out_csv, index=False)

    # Highlight potential P/2 -> P revisions and anti-phase targets
    ratio = out_df["p_gp_map"] / out_df["p_lit"]
    revisions = out_df[(ratio > 1.85) & (ratio < 2.15) & (out_df["d_lnz_p2"] > 10.0)]
    antiphase = out_df[out_df["dphi_deg"].abs() > 135.0]

    # Check Ablation (b) failure rate on anti-phase stars
    if len(antiphase) > 0:
        gp_ok = (
            ((np.abs(antiphase["p_gp_map"] - antiphase["p_lit"]) / antiphase["p_lit"]) <= 0.10)
            | ((np.abs(antiphase["p_gp_map"] - 2 * antiphase["p_lit"]) / (2 * antiphase["p_lit"])) <= 0.10)
        )
        pos_fail = (np.abs(antiphase["p_pos_ab"] - antiphase["p_lit"]) / antiphase["p_lit"]) > 0.10
        print(f"\nAnti-phase subset (N={len(antiphase)}): Full GP coherent={gp_ok.sum()}/{len(antiphase)} | Ablation (b) Pos-locked failed={pos_fail.sum()}/{len(antiphase)}")

    print(f"\n=== H24 Tier B Complete ({len(out_df)} stars -> {out_csv.name}) ===")
    print(f"Strong P/2 -> 2*P_lit revision candidates (Delta ln Z > 10): {len(revisions)}")
    print(f"Chromatic anti-phase targets (|Delta phi| > 135 deg):        {len(antiphase)}")
    if len(revisions) > 0:
        print("\n--- Candidate P/2 -> P Revisions ---")
        print(revisions[["name", "p_lit", "p_gp_map", "max_ln_bf", "d_lnz_p2", "p_ls_mb", "p_pos_ab", "dphi_deg"]].to_string(index=False))


if __name__ == "__main__":
    main()
