"""
run_tier_c_discovery.py
Step 7: Discovers new ssrAp stars from Renson & Manfroid (2009, VizieR III/260)
using concurrent IRSA ZTF ingestion + vectorized FP64 GPU Multi-Output GP.
Zero synthetic data. Resume-safe on existing parquets.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import time
import warnings
import requests
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.vizier import Vizier
from run_gp import run_star, DEVICE, DTYPE

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data_tier_c_rm09"
RES_DIR = ROOT / "results"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

MAX_WORKERS = 6
MIN_ZTF_EPOCHS = 50


def load_rm09_faint_northern() -> pd.DataFrame:
    """Query VizieR III/260 via Harvard asu-tsv (cached) for faint (V >= 12.0), northern (Dec > -25) CP stars not in H24."""
    cache_tsv = ROOT / "rm09_catalog.tsv"
    if cache_tsv.exists() and cache_tsv.stat().st_size > 10000:
        tsv_text = cache_tsv.read_text(encoding="utf-8", errors="replace")
    else:
        url = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
        params = {
            "-source": "III/260/catalog",
            "-out": "Seq,SpType,Vmag,RAJ2000,DEJ2000",
            "-out.max": "unlimited",
        }
        tsv_text = None
        for attempt in range(4):
            try:
                r = requests.get(url, params=params, timeout=120)
                r.raise_for_status()
                if "RAJ2000" in r.text:
                    tsv_text = r.text
                    cache_tsv.write_text(tsv_text, encoding="utf-8")
                    break
            except Exception as e:
                print(f"  [WARN] III/260 attempt {attempt+1} failed: {e}")
                time.sleep(5 * (attempt + 1))
        if tsv_text is None:
            raise RuntimeError("Failed to download III/260/catalog after 4 attempts")

    lines = [ln for ln in tsv_text.splitlines() if not ln.startswith("#") and ln.strip()]
    # Skip unit row (index 1) and dashed separator row (index 2)
    tsv_body = "\n".join([lines[0]] + lines[3:])
    df = pd.read_csv(io.StringIO(tsv_body), sep="\t")
    df.columns = [c.strip() for c in df.columns]
    cols = {c.lower(): c for c in df.columns}
    print(f"[INFO] III/260 columns: {list(df.columns)} (total {len(df)} rows)")

    ra_c = next(cols[k] for k in ["raj2000", "_raj2000", "ra_icrs", "ra"] if k in cols)
    de_c = next(cols[k] for k in ["dej2000", "_dej2000", "de_icrs", "dec"] if k in cols)
    v_c = next(cols[k] for k in ["vmag", "mag", "v"] if k in cols)
    id_c = next((cols[k] for k in ["renson", "seq", "id", "hd", "name"] if k in cols), df.columns[0])
    sp_c = next((cols[k] for k in ["sptype", "sp", "class"] if k in cols), None)

    df["_v"] = pd.to_numeric(df[v_c], errors="coerce")
    df = df[df["_v"] >= 12.0].copy()

    # Parse coordinates
    ra_vals, de_vals = df[ra_c].tolist(), df[de_c].tolist()
    if isinstance(ra_vals[0], str):
        coords = SkyCoord(ra_vals, de_vals, unit=(u.hourangle, u.deg))
    else:
        coords = SkyCoord(np.array(ra_vals, dtype=float) * u.deg, np.array(de_vals, dtype=float) * u.deg)

    df["ra"] = coords.ra.deg
    df["dec"] = coords.dec.deg
    df = df[df["dec"] > -25.0].copy().reset_index(drop=True)

    # Exclude stars already in Hummerich et al. (2024) within 15 arcsec
    h24_path = ROOT / "tier_b_h24_manifest.csv"
    if h24_path.exists():
        h24 = pd.read_csv(h24_path)
        c_rm = SkyCoord(df["ra"].to_numpy() * u.deg, df["dec"].to_numpy() * u.deg)
        c_h24 = SkyCoord(h24["ra"].to_numpy() * u.deg, h24["dec"].to_numpy() * u.deg)
        _, sep2d, _ = c_rm.match_to_catalog_sky(c_h24)
        keep = sep2d > (15.0 * u.arcsec)
        print(f"[INFO] Excluded {(~keep).sum()} stars overlapping with H24.")
        df = df[keep].reset_index(drop=True)

    rows = []
    for _, r in df.iterrows():
        raw_id = str(r[id_c]).strip().replace(" ", "_").replace("/", "_")
        rows.append({
            "name": f"RM09_{raw_id}",
            "ra": float(r["ra"]),
            "dec": float(r["dec"]),
            "vmag": float(r["_v"]),
            "sptype": str(r[sp_c]).strip() if sp_c else "",
            "p_lit": np.nan,
            "tier": "C",
        })
    return pd.DataFrame(rows).drop_duplicates(subset=["name"]).reset_index(drop=True)


def fetch_ztf_one(row_dict: dict) -> dict | None:
    """Downloads ZTF g/r/i via IRSA for one target (resume-safe)."""
    fname = DATA_DIR / f"{row_dict['name']}.parquet"
    if fname.exists():
        df = pd.read_parquet(fname)
    else:
        url = "https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves"
        params = {
            "POS": f"CIRCLE {row_dict['ra']:.6f} {row_dict['dec']:.6f} 0.00083",
            "BAD_CATFLAGS_MASK": "32768",
            "FORMAT": "CSV",
        }
        df = pd.DataFrame()
        for attempt in range(2):
            try:
                r = requests.get(url, params=params, timeout=45)
                r.raise_for_status()
                if "mjd" in r.text.lower():
                    raw = pd.read_csv(io.StringIO(r.text))
                    if not raw.empty and "mjd" in raw.columns:
                        raw = raw[(raw["catflags"] == 0) & (raw["magerr"] > 0) & (raw["magerr"] < 0.5)]
                        frames = []
                        for filt, grp in raw.groupby("filtercode"):
                            top_oid = grp["oid"].value_counts().index[0]
                            sub = grp[grp["oid"] == top_oid]
                            frames.append(pd.DataFrame({
                                "t": sub["mjd"].to_numpy(dtype=float) - 49999.5,
                                "y": sub["mag"].to_numpy(dtype=float),
                                "sigma": sub["magerr"].to_numpy(dtype=float),
                                "modality": f"ZTF_{filt}",
                                "kind": "phot",
                            }))
                        if frames:
                            df = pd.concat(frames, ignore_index=True)
                break
            except Exception:
                time.sleep(1.5 * (attempt + 1))

        # Save even if empty (0-row marker) so resume doesn't re-query empty sky
        df.to_parquet(fname, index=False)

    if len(df) < MIN_ZTF_EPOCHS or df["modality"].nunique() < 2:
        return None
    return {**row_dict, "file": str(fname), "n_rows": len(df)}


def main():
    roster = load_rm09_faint_northern()
    print(f"Faint northern III/260 targets to query: {len(roster)}")

    manifest = []
    done = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = [ex.submit(fetch_ztf_one, r.to_dict()) for _, r in roster.iterrows()]
        for fut in as_completed(futs):
            done += 1
            res = fut.result()
            if res is not None:
                manifest.append(res)
            if done % 25 == 0 or done == len(roster):
                print(f"  Ingested {done}/{len(roster)} | Usable (>= {MIN_ZTF_EPOCHS} epochs, >=2 bands): {len(manifest)}")

    man_df = pd.DataFrame(manifest).sort_values("name").reset_index(drop=True)
    man_df.to_csv(ROOT / "tier_c_rm09_manifest.csv", index=False)
    print(f"\nRunning GPU Multi-Output GP on {DEVICE} ({DTYPE}) for {len(man_df)} usable III/260 stars...")

    results = []
    for idx, row in man_df.iterrows():
        r = run_star(row)
        if r:
            r["vmag"] = row["vmag"]
            r["sptype"] = row["sptype"]
            results.append(r)
        if (idx + 1) % 25 == 0 or (idx + 1) == len(man_df):
            print(f"  GPU progress: {idx+1}/{len(man_df)}")

    out_df = pd.DataFrame(results)
    out_csv = RES_DIR / "tier_c_rm09_summary.csv"
    out_df.to_csv(out_csv, index=False)

    # Filter high-confidence new ssrAp candidates (P >= 50 d, ln B_10 >= 25, outside 1-yr alias window)
    is_1yr = (out_df["p_gp_map"] >= 347.0) & (out_df["p_gp_map"] <= 383.0)
    cands = out_df[(out_df["p_gp_map"] >= 50.0) & (out_df["max_ln_bf"] >= 25.0) & (~is_1yr)].copy()
    cands = cands.sort_values("max_ln_bf", ascending=False)
    cand_csv = RES_DIR / "tier_c_new_ssrap_candidates.csv"
    cands.to_csv(cand_csv, index=False)

    print(f"\n=== Tier C Discovery Complete ({len(out_df)} stars -> {out_csv.name}) ===")
    print(f"High-confidence new ssrAp candidates (P >= 50 d, lnB >= 25, non-1yr): {len(cands)}")
    if len(cands) > 0:
        cols = ["name", "vmag", "sptype", "p_gp_map", "p_min_05", "max_ln_bf", "d_lnz_p2", "p_ls_mb", "p_pos_ab", "dphi_deg"]
        print("\n--- Top New ssrAp Candidates ---")
        print(cands[cols].head(25).to_string(index=False))


if __name__ == "__main__":
    main()
