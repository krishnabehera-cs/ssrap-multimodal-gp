"""
fetch_tier_a.py
Builds the Tier A bright magnetic Ap benchmark (~50-84 stars) from Mathys (2017, J/A+A/601/A14).
Downloads real archival <Bz>, <B> (VizieR Harvard mirror) + Gaia DR3 epoch photometry.
Saves per-star parquets to C:\astro\ssrap_gp_pilot\data_tier_a\ and tier_a_manifest.csv.
"""
from pathlib import Path
import time
import warnings
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.vizier import Vizier
from astroquery.gaia import Gaia

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data_tier_a"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAG_CATS = [
    "J/A+AS/123/353",   # Mathys et al. (1997) <B>, <Bz>
    "J/A+A/601/A14",    # Mathys (2017) <B>, <Bz>
    "J/MNRAS/483/3127", # Sikora et al. / Bychkov-linked longitudinal fields
    "J/MNRAS/514/3485", # Giarrusso et al. (2022) <Bz>
    "J/A+A/703/A102",   # Mathys et al. (2025) ssrAp <B>, <Bz>
]

_VIZIER_CAT_CACHE: dict[str, list[pd.DataFrame]] = {}


def make_vizier(row_limit: int = -1) -> Vizier:
    v = Vizier(columns=["*"], row_limit=row_limit)
    v.VIZIER_SERVER = "vizier.cfa.harvard.edu"
    return v


def extract_magnetic_from_df(df: pd.DataFrame) -> pd.DataFrame:
    """Defensively extracts epoch-resolved <Bz> and <B> / <H> with unified JD - 2450000."""
    cols = {c.lower().strip(): c for c in df.columns}
    t_col = next(
        (cols[k] for k in ["hjd", "jd", "bjd", "mjd", "hjd-2400000", "jd-2400000", "hjd-2440000"] if k in cols),
        None,
    )
    if t_col is None:
        return pd.DataFrame()

    t_raw = pd.to_numeric(df[t_col], errors="coerce").to_numpy(dtype=float)
    med_t = np.nanmedian(t_raw)
    if not np.isfinite(med_t):
        return pd.DataFrame()

    if med_t > 2.4e6:
        t_norm = t_raw - 2450000.0
    elif med_t > 30000.0:  # HJD - 2400000 or MJD
        t_norm = t_raw - 50000.0
    elif med_t > 1000.0:   # HJD - 2440000 (Mathys 1997 Table 3)
        t_norm = t_raw - 10000.0
    else:
        return pd.DataFrame()

    frames = []
    specs = [
        ("Bz", ["<bz>", "bz", "be", "bl", "b_z", "<hz>", "hz"], ["e_<bz>", "e_bz", "e_be", "e_bl", "e_<hz>"], "Bz"),
        ("Bmod", ["<b>", "<h>", "bs", "bmod", "b"], ["e_<b>", "e_<h>", "e_bs", "e_bmod", "e_b"], "Bmod"),
    ]
    for label, v_keys, e_keys, kind in specs:
        v_col = next((cols[k] for k in v_keys if k in cols), None)
        if v_col is None:
            continue
        e_col = next((cols[k] for k in e_keys if k in cols), None)
        vals = pd.to_numeric(df[v_col], errors="coerce").to_numpy(dtype=float)
        if e_col is not None:
            errs = pd.to_numeric(df[e_col], errors="coerce").to_numpy(dtype=float)
            fallback = max(50.0, 0.05 * float(np.nanstd(vals))) if np.isfinite(np.nanstd(vals)) else 100.0
            errs = np.where(np.isfinite(errs) & (errs > 0), errs, fallback)
        else:
            fallback = max(50.0, 0.05 * float(np.nanstd(vals))) if np.isfinite(np.nanstd(vals)) else 100.0
            errs = np.full_like(vals, fallback)

        mask = np.isfinite(t_norm) & np.isfinite(vals) & np.isfinite(errs) & (errs > 0)
        if mask.sum() >= 3:
            frames.append(pd.DataFrame({
                "t": t_norm[mask],
                "y": vals[mask],
                "sigma": errs[mask],
                "modality": f"Mag_{label}",
                "kind": kind,
            }))

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_vizier_magnetic(star_name: str, ra: float, dec: float) -> pd.DataFrame:
    viz = make_vizier()
    coord = SkyCoord(ra * u.deg, dec * u.deg)
    frames = []
    star_num = star_name.replace("HD_", "").replace("_", " ").strip()
    match_keys = {star_name, star_num, f"HD {star_num}", f"HD{star_num}"}

    for cat in MAG_CATS:
        try:
            tables = viz.query_region(coord, radius=30 * u.arcsec, catalog=cat)
            for tbl in tables:
                ext = extract_magnetic_from_df(tbl.to_pandas())
                if not ext.empty:
                    frames.append(ext)
        except Exception:
            pass

    # Star-indexed magnetic tables lacking _RA/_DE
    for cat in ["J/A+AS/123/353", "J/MNRAS/483/3127"]:
        try:
            if cat not in _VIZIER_CAT_CACHE:
                _VIZIER_CAT_CACHE[cat] = [t.to_pandas() for t in viz.get_catalogs(cat)]
            for df in _VIZIER_CAT_CACHE[cat]:
                id_col = next((c for c in ["HD", "Name", "Star"] if c in df.columns), None)
                if id_col is None:
                    continue
                sub = df[df[id_col].astype(str).str.strip().isin(match_keys)]
                if not sub.empty:
                    ext = extract_magnetic_from_df(sub)
                    if not ext.empty:
                        frames.append(ext)
        except Exception:
            pass

    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["t_r"] = np.round(out["t"], 2)
    return out.drop_duplicates(subset=["modality", "t_r"]).drop(columns=["t_r"])


def fetch_gaia_epoch_phot(ra: float, dec: float) -> pd.DataFrame:
    """Fetch Gaia DR3 G, BP, RP epoch photometry via DATAMODEL_STANDARD."""
    try:
        q = f"""
        SELECT TOP 1 source_id, has_epoch_photometry,
               DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.6f}, {dec:.6f})) AS dist
        FROM gaiadr3.gaia_source
        WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, 0.005))
        ORDER BY dist ASC
        """
        res = Gaia.launch_job_async(q).get_results()
        if len(res) == 0 or not bool(res["has_epoch_photometry"][0]):
            return pd.DataFrame()
        gaia_id = int(res["source_id"][0])

        datalink = Gaia.load_data(
            ids=[gaia_id],
            data_release="Gaia DR3",
            retrieval_type="EPOCH_PHOTOMETRY",
            data_structure="DATAMODEL_STANDARD",
            format="votable",
            verbose=False,
        )
        if not datalink:
            return pd.DataFrame()

        key = next(iter(datalink.keys()))
        tbl = datalink[key][0].to_table().to_pandas()
        if "rejected_by_photometry" in tbl.columns:
            tbl = tbl[~tbl["rejected_by_photometry"].astype(bool)]

        if "band" in tbl.columns and "time" in tbl.columns:
            tbl = tbl[tbl["flux_over_error"] > 5].copy()
            sig = np.clip(1.085736 / tbl["flux_over_error"].to_numpy(dtype=float), 0.002, 0.5)
            return pd.DataFrame({
                "t": tbl["time"].to_numpy(dtype=float) + 5197.5,
                "y": tbl["mag"].to_numpy(dtype=float),
                "sigma": sig,
                "modality": "Gaia_" + tbl["band"].astype(str),
                "kind": "phot",
            })

        frames = []
        band_specs = [
            ("G", "g_transit_time", "g_transit_mag", "g_transit_flux_over_error", "variability_flag_g_reject"),
            ("BP", "bp_obs_time", "bp_mag", "bp_flux_over_error", "variability_flag_bp_reject"),
            ("RP", "rp_obs_time", "rp_mag", "rp_flux_over_error", "variability_flag_rp_reject"),
        ]
        for band, t_c, m_c, f_c, r_c in band_specs:
            if {t_c, m_c, f_c}.issubset(tbl.columns):
                sub = tbl.copy()
                if r_c in sub.columns:
                    sub = sub[~sub[r_c].astype(bool)]
                t_arr = pd.to_numeric(sub[t_c], errors="coerce").to_numpy(dtype=float)
                m_arr = pd.to_numeric(sub[m_c], errors="coerce").to_numpy(dtype=float)
                f_arr = pd.to_numeric(sub[f_c], errors="coerce").to_numpy(dtype=float)
                mask = np.isfinite(t_arr) & np.isfinite(m_arr) & np.isfinite(f_arr) & (f_arr > 5)
                if mask.sum() >= 4:
                    frames.append(pd.DataFrame({
                        "t": t_arr[mask] + 5197.5,
                        "y": m_arr[mask],
                        "sigma": np.clip(1.085736 / f_arr[mask], 0.002, 0.5),
                        "modality": f"Gaia_{band}",
                        "kind": "phot",
                    }))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def get_tier_a_roster() -> pd.DataFrame:
    """Pull bright magnetic Ap roster from Mathys (2017, J/A+A/601/A14 Table 1)."""
    viz = make_vizier()
    tables = viz.get_catalogs("J/A+A/601/A14")
    roster = None
    for t in tables:
        df = t.to_pandas()
        cols = {c.lower(): c for c in df.columns}
        if any(k in cols for k in ["hd/hde", "hd", "name", "star"]) and any(k in cols for k in ["raj2000", "_raj2000", "_ra"]):
            roster = df
            break
    if roster is None:
        raise RuntimeError("Could not locate coordinate table in J/A+A/601/A14")

    cols = {c.lower(): c for c in roster.columns}
    name_c = next(cols[k] for k in ["hd/hde", "hd", "name", "star"] if k in cols)
    ra_c = next(cols[k] for k in ["raj2000", "_raj2000", "_ra"] if k in cols)
    de_c = next(cols[k] for k in ["dej2000", "_dej2000", "_de"] if k in cols)
    p_c = next((cols[k] for k in ["per", "prot", "p"] if k in cols), None)

    rows = []
    for _, r in roster.iterrows():
        raw_name = str(r[name_c]).strip()
        star_name = f"HD_{raw_name}" if raw_name.isdigit() else raw_name.replace(" ", "_")
        ra_v, de_v = r[ra_c], r[de_c]
        if isinstance(ra_v, str):
            c = SkyCoord(ra_v, de_v, unit=(u.hourangle, u.deg))
            ra_deg, dec_deg = float(c.ra.deg), float(c.dec.deg)
        else:
            ra_deg, dec_deg = float(ra_v), float(de_v)
        p_lit = pd.to_numeric(r[p_c], errors="coerce") if p_c else np.nan
        rows.append({"name": star_name, "ra": ra_deg, "dec": dec_deg, "p_lit": float(p_lit) if np.isfinite(p_lit) else np.nan, "tier": "A"})

    return pd.DataFrame(rows).drop_duplicates(subset=["name"]).reset_index(drop=True)


def main():
    roster = get_tier_a_roster()
    print(f"Loaded {len(roster)} Tier A targets from Mathys (2017, J/A+A/601/A14).")
    manifest = []

    for idx, row in roster.iterrows():
        name = row["name"]
        fname = OUT_DIR / f"{name}.parquet"
        if fname.exists():
            comb = pd.read_parquet(fname)
        else:
            mag_df = fetch_vizier_magnetic(name, row["ra"], row["dec"])
            gaia_df = fetch_gaia_epoch_phot(row["ra"], row["dec"])
            non_empty = [d for d in [mag_df, gaia_df] if not d.empty]
            if not non_empty:
                continue
            comb = pd.concat(non_empty, ignore_index=True)
            comb.to_parquet(fname, index=False)
            time.sleep(0.25)

        if comb.empty:
            continue
        counts = comb["modality"].value_counts().to_dict()
        n_bz = counts.get("Mag_Bz", 0)
        n_bmod = counts.get("Mag_Bmod", 0)
        n_phot = sum(v for k, v in counts.items() if k.startswith("Gaia_"))
        print(f"[{idx+1:2d}/{len(roster)}] {name:14s} | P_lit={row['p_lit']:7.1f} | Bz={n_bz:3d} Bmod={n_bmod:3d} Gaia={n_phot:3d}")
        manifest.append({
            **row.to_dict(),
            "file": str(fname),
            "n_rows": len(comb),
            "n_bz": n_bz,
            "n_bmod": n_bmod,
            "n_phot": n_phot,
        })

    out_csv = ROOT / "tier_a_manifest.csv"
    out_df = pd.DataFrame(manifest)
    out_df.to_csv(out_csv, index=False)
    n_tot = len(out_df)
    n_with_bz = int((out_df["n_bz"] > 0).sum()) if n_tot else 0
    n_joint = int((((out_df["n_bz"] > 0) | (out_df["n_bmod"] > 0)) & (out_df["n_phot"] > 0)).sum()) if n_tot else 0
    print(f"\nDone. Saved {n_tot} non-empty Tier A stars to {out_csv} | n_bz>0: {n_with_bz} | joint mag+Gaia: {n_joint}")


if __name__ == "__main__":
    main()
