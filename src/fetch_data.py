"""
fetch_data.py
Downloads real archival photometry & magnetic time series for the 10-star ssrAp pilot.
Zero synthetic data. Unifies all timestamps to JD_OFF = JD - 2450000.0.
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
from astroquery.gaia import Gaia

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

TIER_A_STARS = [
    {"name": "HD 126515", "p_lit": 129.95,  "tier": "A"},
    {"name": "HD 18078",  "p_lit": 1358.0,  "tier": "A"},
    {"name": "HD 187474", "p_lit": 2345.0,  "tier": "A"},
    {"name": "HD 94660",  "p_lit": 2830.0,  "tier": "A"},
    {"name": "HD 50169",  "p_lit": 10600.0, "tier": "A"},
]

MAG_VIZIER_CATS = [
    "J/A+AS/123/353",   # Mathys et al. (1997) <B>, <Bz>
    "J/A+A/601/A14",    # Mathys (2017) Ap stars with resolved Zeeman split lines
    "J/MNRAS/483/3127", # Sikora et al. / Bychkov-linked longitudinal fields
    "J/MNRAS/514/3485", # Giarrusso et al. (2022) 20-yr monitoring of CP stars
    "J/A+A/703/A102",   # Mathys et al. (2025) ssrAp spectroscopic observations
]


VIZIER_SERVER = "vizier.cfa.harvard.edu"


def make_vizier(**kwargs) -> Vizier:
    """Create a Vizier client pinned to a working mirror."""
    v = Vizier(**kwargs)
    v.VIZIER_SERVER = VIZIER_SERVER
    return v


def resolve_coords_and_ids(star_name: str) -> dict:
    """Resolve ICRS coordinates via CDS Sesame and HIP ID via VizieR I/239/hip_main."""
    coord = SkyCoord.from_name(star_name)
    hip_id = None
    try:
        viz = make_vizier(columns=["HIP"], row_limit=1)
        res = viz.query_region(coord, radius=30 * u.arcsec, catalog="I/239/hip_main")
        if res and len(res[0]) > 0:
            hip_id = int(res[0]["HIP"][0])
    except Exception as e:
        print(f"  [WARN] HIP lookup failed for {star_name}: {e}")

    return {
        "ra": float(coord.ra.deg),
        "dec": float(coord.dec.deg),
        "hip_id": hip_id,
        "gaia_dr3_id": None,
    }


def fetch_hipparcos_ep(hip_id: int | None) -> pd.DataFrame:
    if hip_id is None:
        return pd.DataFrame()
    url = (
        "https://cdsarc.cds.unistra.fr/viz-bin/nph-Plot/w/Vgraph/txt"
        f"?I/239/hip_main&HIP={hip_id}"
    )
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        rows = []
        for line in r.text.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) >= 3:
                try:
                    t_jd_off = float(parts[0]) - 10000.0
                    mag = float(parts[1])
                    err = float(parts[2])
                    if np.isfinite(t_jd_off) and np.isfinite(mag) and 0 < err < 0.5:
                        rows.append((t_jd_off, mag, err, "Hipparcos_Hp", "phot"))
                except ValueError:
                    continue
        return pd.DataFrame(rows, columns=["t", "y", "sigma", "modality", "kind"])
    except Exception as e:
        print(f"  [WARN] Hipparcos fetch failed for HIP {hip_id}: {e}")
        return pd.DataFrame()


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
        out_frames = []
        for filt, grp in df.groupby("filtercode"):
            top_oid = grp["oid"].value_counts().index[0]
            sub = grp[grp["oid"] == top_oid].copy()
            sub_out = pd.DataFrame({
                "t": sub["mjd"].to_numpy(dtype=float) - 49999.5,
                "y": sub["mag"].to_numpy(dtype=float),
                "sigma": sub["magerr"].to_numpy(dtype=float),
                "modality": f"ZTF_{filt}",
                "kind": "phot",
            })
            out_frames.append(sub_out)
        return pd.concat(out_frames, ignore_index=True) if out_frames else pd.DataFrame()
    except Exception as e:
        print(f"  [WARN] ZTF IRSA fetch failed: {e}")
        return pd.DataFrame()


def fetch_asassn(ra: float, dec: float, client=None) -> pd.DataFrame:
    if client is None:
        return pd.DataFrame()
    import concurrent.futures

    def _query():
        lcs = client.cone_search(
            ra_deg=ra, dec_deg=dec, radius=10.0, units="arcsec",
            catalog="master_list", download=True
        )
        if lcs is None or len(lcs.catalog_info) == 0:
            return pd.DataFrame()
        asassn_id = lcs.catalog_info["asas_sn_id"].iloc[0]
        lc_df = lcs[asassn_id].data.copy()
        if "quality" in lc_df.columns:
            lc_df = lc_df[lc_df["quality"] == "G"]
        lc_df = lc_df[(lc_df["mag_err"] > 0) & (lc_df["mag_err"] < 0.5)].copy()
        if lc_df.empty:
            return pd.DataFrame()

        t_col = "jd" if "jd" in lc_df.columns else "hjd"
        filt_col = "phot_filter" if "phot_filter" in lc_df.columns else "Filter"
        return pd.DataFrame({
            "t": lc_df[t_col].to_numpy(dtype=float) - 2450000.0,
            "y": lc_df["mag"].to_numpy(dtype=float),
            "sigma": lc_df["mag_err"].to_numpy(dtype=float),
            "modality": "ASASSN_" + lc_df[filt_col].astype(str),
            "kind": "phot",
        })

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(_query)
            return fut.result(timeout=60)
    except Exception as e:
        print(f"  [WARN] ASAS-SN fetch failed/timed out: {e}")
        return pd.DataFrame()


def fetch_gaia_epoch_phot(ra: float, dec: float, gaia_id: int | None) -> pd.DataFrame:
    try:
        if gaia_id is None:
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

        if "band" in tbl.columns:
            if "rejected_by_variability" in tbl.columns:
                tbl = tbl[~tbl["rejected_by_variability"].astype(bool)]
            tbl = tbl[tbl["flux_over_error"] > 5].copy()
            sigma_mag = 1.085736 / tbl["flux_over_error"].to_numpy(dtype=float)
            return pd.DataFrame({
                "t": tbl["time"].to_numpy(dtype=float) + 5197.5,
                "y": tbl["mag"].to_numpy(dtype=float),
                "sigma": np.clip(sigma_mag, 0.002, 0.5),
                "modality": "Gaia_" + tbl["band"].astype(str),
                "kind": "phot",
            })

        band_specs = [
            ("G", "g_transit_time", "g_transit_mag", "g_transit_flux_over_error", "variability_flag_g_reject"),
            ("BP", "bp_obs_time", "bp_mag", "bp_flux_over_error", "variability_flag_bp_reject"),
            ("RP", "rp_obs_time", "rp_mag", "rp_flux_over_error", "variability_flag_rp_reject"),
        ]
        out_frames = []
        for band, t_c, m_c, foe_c, rej_c in band_specs:
            if t_c not in tbl.columns or m_c not in tbl.columns or foe_c not in tbl.columns:
                continue
            sub = tbl.copy()
            if rej_c in sub.columns:
                sub = sub[~sub[rej_c].astype(bool)]
            t_arr = pd.to_numeric(sub[t_c], errors="coerce").to_numpy(dtype=float)
            m_arr = pd.to_numeric(sub[m_c], errors="coerce").to_numpy(dtype=float)
            foe_arr = pd.to_numeric(sub[foe_c], errors="coerce").to_numpy(dtype=float)
            mask = np.isfinite(t_arr) & np.isfinite(m_arr) & np.isfinite(foe_arr) & (foe_arr > 5)
            if mask.any():
                sigma_mag = 1.085736 / foe_arr[mask]
                out_frames.append(pd.DataFrame({
                    "t": t_arr[mask] + 5197.5,
                    "y": m_arr[mask],
                    "sigma": np.clip(sigma_mag, 0.002, 0.5),
                    "modality": f"Gaia_{band}",
                    "kind": "phot",
                }))
        return pd.concat(out_frames, ignore_index=True) if out_frames else pd.DataFrame()
    except Exception as e:
        print(f"  [WARN] Gaia DR3 epoch photometry unavailable/failed: {e}")
        return pd.DataFrame()


def _extract_magnetic_from_df(df: pd.DataFrame) -> list[pd.DataFrame]:
    """Extract normalized Bz / Bmod time-series DataFrames from a VizieR table."""
    cols = {c.lower(): c for c in df.columns}
    t_col = next(
        (cols[k] for k in ["hjd", "jd", "bjd", "mjd", "hjd-2400000", "jd-2400000", "time"] if k in cols),
        None,
    )
    if t_col is None:
        return []
    t_raw = pd.to_numeric(df[t_col], errors="coerce").to_numpy(dtype=float)
    med = np.nanmedian(t_raw)
    if not np.isfinite(med):
        return []
    if med > 2.4e6:
        t_norm = t_raw - 2450000.0
    elif med > 30000.0:
        t_norm = t_raw - 50000.0
    elif 1000.0 < med < 20000.0:
        # J/A+AS/123/353 stores HJD - 2440000.0
        t_norm = t_raw - 10000.0
    else:
        return []

    candidates = [
        ("Bz", ["<bz>", "bz", "be", "bl", "b_z"], ["e_<bz>", "e_bz", "e_be", "e_bl"], "Bz"),
        ("Bmod", ["<b>", "<h>", "bs", "bmod", "b"], ["e_<b>", "e_<h>", "e_bs", "e_bmod", "e_b"], "Bmod"),
    ]
    out = []
    for label, val_keys, err_keys, kind in candidates:
        v_col = next((cols[k] for k in val_keys if k in cols), None)
        if v_col is None:
            continue
        e_col = next((cols[k] for k in err_keys if k in cols), None)
        vals = pd.to_numeric(df[v_col], errors="coerce").to_numpy(dtype=float)
        if e_col is not None:
            errs = pd.to_numeric(df[e_col], errors="coerce").to_numpy(dtype=float)
        else:
            std_v = np.nanstd(vals)
            errs = np.full_like(vals, max(50.0, 0.05 * std_v) if np.isfinite(std_v) else 50.0)

        mask = np.isfinite(t_norm) & np.isfinite(vals) & np.isfinite(errs) & (errs > 0)
        if mask.sum() >= 3:
            out.append(pd.DataFrame({
                "t": t_norm[mask],
                "y": vals[mask],
                "sigma": errs[mask],
                "modality": f"Mag_{label}",
                "kind": kind,
            }))
    return out


_VIZIER_CAT_CACHE: dict[str, list[pd.DataFrame]] = {}


def fetch_vizier_magnetic(star_name: str, ra: float, dec: float) -> pd.DataFrame:
    viz = make_vizier(columns=["*"], row_limit=-1)
    coord = SkyCoord(ra * u.deg, dec * u.deg)
    frames = []
    star_num = star_name.split()[-1].strip()

    for cat in MAG_VIZIER_CATS:
        try:
            tables = viz.query_region(coord, radius=30 * u.arcsec, catalog=cat)
            for tbl in tables:
                frames.extend(_extract_magnetic_from_df(tbl.to_pandas()))
        except Exception:
            pass

    # Also query star-indexed magnetic tables lacking _RA/_DE (e.g. J/A+AS/123/353 table 3, J/MNRAS/483/3127 table 1)
    for cat in ["J/A+AS/123/353", "J/MNRAS/483/3127"]:
        try:
            if cat not in _VIZIER_CAT_CACHE:
                _VIZIER_CAT_CACHE[cat] = [t.to_pandas() for t in viz.get_catalogs(cat)]
            for df in _VIZIER_CAT_CACHE[cat]:
                id_col = next((c for c in ["HD", "Name", "Star"] if c in df.columns), None)
                if id_col is None:
                    continue
                sub = df[df[id_col].astype(str).str.strip().isin([star_name, star_num, f"HD{star_num}"])]
                if not sub.empty:
                    frames.extend(_extract_magnetic_from_df(sub))
        except Exception:
            pass

    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["t_round"] = np.round(out["t"], 2)
    out = out.drop_duplicates(subset=["modality", "t_round"]).drop(columns=["t_round"])
    return out


def select_tier_b_targets(n_select: int = 5) -> list[dict]:
    viz = make_vizier(columns=["*"], row_limit=-1)
    tables = viz.get_catalogs("J/A+A/692/A231")
    if not tables:
        raise RuntimeError("Could not retrieve VizieR catalog J/A+A/692/A231")

    dfs = [t.to_pandas() for t in tables]
    main_df = next(
        (d for d in dfs if any(c.lower() in {"per", "p", "prot", "period"} for c in d.columns)),
        max(dfs, key=len),
    )
    cols = {c.lower(): c for c in main_df.columns}
    print(f"[INFO] J/A+A/692/A231 columns: {list(main_df.columns)}")

    ra_c = next(cols[k] for k in ["raj2000", "_raj2000", "ra_icrs", "ra"] if k in cols)
    de_c = next(cols[k] for k in ["dej2000", "_dej2000", "de_icrs", "dec"] if k in cols)
    p_c = next(cols[k] for k in ["per", "p", "prot", "period"] if k in cols)
    name_c = next((cols[k] for k in ["id", "name", "star", "gaia", "ztf"] if k in cols), main_df.columns[0])
    g_c = next((cols[k] for k in ["gmag", "g", "phot_g_mean_mag"] if k in cols), None)

    df = main_df.copy()
    df["_p"] = pd.to_numeric(df[p_c], errors="coerce")
    df = df[(df["_p"] >= 60.0) & (df["_p"] <= 950.0)].copy()
    if g_c is not None:
        df["_g"] = pd.to_numeric(df[g_c], errors="coerce")
        df = df[(df["_g"] >= 13.5) & (df["_g"] <= 16.5)].copy()

    df = df.sort_values("_p").reset_index(drop=True)
    idxs = np.linspace(0, len(df) - 1, min(20, len(df)), dtype=int)

    selected = []
    for idx in idxs:
        if len(selected) >= n_select:
            break
        row = df.iloc[idx]
        ra_val, de_val = row[ra_c], row[de_c]
        if isinstance(ra_val, str):
            c = SkyCoord(ra_val, de_val, unit=(u.hourangle, u.deg))
            ra_deg, dec_deg = float(c.ra.deg), float(c.dec.deg)
        else:
            ra_deg, dec_deg = float(ra_val), float(de_val)

        ztf_test = fetch_ztf_irsa(ra_deg, dec_deg)
        if not ztf_test.empty and {"ZTF_zg", "ZTF_zr"}.issubset(set(ztf_test["modality"])):
            selected.append({
                "name": f"TierB_{str(row[name_c]).strip().replace(' ', '_')}",
                "ra": ra_deg,
                "dec": dec_deg,
                "p_lit": float(row["_p"]),
                "tier": "B",
                "ztf_cache": ztf_test,
            })
            print(f"  [Tier B] Selected {selected[-1]['name']} (P_lit={selected[-1]['p_lit']:.2f} d)")
        time.sleep(0.5)
    return selected


def main():
    try:
        from pyasassn.client import SkyPatrolClient
        asassn_client = SkyPatrolClient(verbose=False)
    except Exception as e:
        print(f"[WARN] pyasassn unavailable ({e}); proceeding without ASAS-SN.")
        asassn_client = None

    manifest = []

    for item in TIER_A_STARS:
        print(f"\n=== Fetching Tier A: {item['name']} (P_lit={item['p_lit']} d) ===")
        meta = resolve_coords_and_ids(item["name"])
        dfs = [
            fetch_vizier_magnetic(item["name"], meta["ra"], meta["dec"]),
            fetch_hipparcos_ep(meta["hip_id"]),
            fetch_asassn(meta["ra"], meta["dec"], asassn_client),
            fetch_gaia_epoch_phot(meta["ra"], meta["dec"], meta["gaia_dr3_id"]),
        ]
        non_empty = [d for d in dfs if not d.empty]
        comb = pd.concat(non_empty, ignore_index=True) if non_empty else pd.DataFrame(
            columns=["t", "y", "sigma", "modality", "kind"]
        )
        fname = DATA_DIR / f"{item['name'].replace(' ', '_')}.parquet"
        comb.to_parquet(fname, index=False)
        counts = comb["modality"].value_counts().to_dict() if not comb.empty else {}
        print(f"  Saved {len(comb)} rows -> {fname.name} | {counts}")
        manifest.append({**item, **meta, "file": str(fname), "n_rows": len(comb)})

    print("\n=== Selecting Tier B from VizieR J/A+A/692/A231 ===")
    tier_b = select_tier_b_targets(n_select=5)
    for item in tier_b:
        print(f"\n=== Fetching Tier B: {item['name']} (P_lit={item['p_lit']:.2f} d) ===")
        ztf_df = item.pop("ztf_cache")
        dfs = [
            ztf_df,
            fetch_asassn(item["ra"], item["dec"], asassn_client),
            fetch_gaia_epoch_phot(item["ra"], item["dec"], None),
        ]
        non_empty = [d for d in dfs if not d.empty]
        comb = pd.concat(non_empty, ignore_index=True) if non_empty else pd.DataFrame(
            columns=["t", "y", "sigma", "modality", "kind"]
        )
        fname = DATA_DIR / f"{item['name']}.parquet"
        comb.to_parquet(fname, index=False)
        counts = comb["modality"].value_counts().to_dict() if not comb.empty else {}
        print(f"  Saved {len(comb)} rows -> {fname.name} | {counts}")
        manifest.append({**item, "file": str(fname), "n_rows": len(comb)})

    pd.DataFrame(manifest).to_csv(ROOT / "pilot_manifest.csv", index=False)
    print(f"\nDone. Manifest saved to {ROOT / 'pilot_manifest.csv'}")


if __name__ == "__main__":
    main()