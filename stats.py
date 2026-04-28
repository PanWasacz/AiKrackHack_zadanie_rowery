"""
stats.py — opcja B
Generuje siatkę H3 res=9 dla Krakowa, Warszawy i Amsterdamu.
Liczy statystyki per hexagon i porównuje miasta.

Pliki wejściowe (w folderze stats/):
  cycling_warszawa.geojson
  cycling_amsterdam.geojson
  racks_warszawa.geojson
  racks_amsterdam.geojson

Pliki wejściowe Kraków (w folderze output/):
  cycling_paths.geojson
  bike_racks.geojson
  hexagons.geojson   ← już policzone wcześniej

Wyniki → stats/:
  stats_krakow.json
  stats_warszawa.json
  stats_amsterdam.json
  porownanie_miast.csv
  hexagons_warszawa.geojson
  hexagons_amsterdam.geojson

Uruchom: python stats.py
"""

import warnings
warnings.filterwarnings("ignore")

import json
import h3
from h3 import LatLngPoly
import numpy as np
import geopandas as gpd
import pandas as pd
from shapely.geometry import Polygon
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path

BASE   = Path(__file__).parent
OUTPUT = BASE / "output"
STATS  = BASE / "stats"
STATS.mkdir(exist_ok=True)

CRS_GEO = "EPSG:4326"
CRS_PL  = "EPSG:2180"
H3_RES  = 9

# ── PARAMETRY MIAST ───────────────────────────────────────────────────────────
CITIES = {
    "Kraków": {
        "area_km2":   327.0,
        "population": 800_000,
        "bbox": {
            "lat_min": 49.97, "lat_max": 50.12,
            "lon_min": 19.80, "lon_max": 20.17,
        },
        "cycling_file": OUTPUT / "cycling_paths.geojson",
        "racks_file":   OUTPUT / "bike_racks.geojson",
        "hexagons_file": OUTPUT / "hexagons.geojson",  # już policzone
    },
    "Warszawa": {
        "area_km2":   517.0,
        "population": 1_860_000,
        "bbox": {
            "lat_min": 51.97, "lat_max": 52.37,
            "lon_min": 20.85, "lon_max": 21.27,
        },
        "cycling_file": STATS / "cycling_warszawa.geojson",
        "racks_file":   STATS / "racks_warszawa.geojson",
        "hexagons_file": None,
    },
    "Amsterdam": {
        "area_km2":   219.0,
        "population": 921_000,
        "bbox": {
            "lat_min": 52.28, "lat_max": 52.43,
            "lon_min":  4.73, "lon_max":  5.08,
        },
        "cycling_file": STATS / "cycling_amsterdam.geojson",
        "racks_file":   STATS / "racks_amsterdam.geojson",
        "hexagons_file": None,
    },
}

# ── HELPERS ───────────────────────────────────────────────────────────────────
def load_gdf(path):
    if path is None or not Path(path).exists():
        return None
    try:
        gdf = gpd.read_file(path)
    except Exception:
        # Fallback: wczytaj przez json i pomiń złe geometrie
        import json
        from shapely.geometry import shape
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        features = []
        skipped  = 0
        for feat in raw.get("features", []):
            try:
                geom = shape(feat["geometry"]) if feat.get("geometry") else None
                if geom is not None and geom.is_valid:
                    feat["geometry"] = geom.__geo_interface__
                    features.append(feat)
                else:
                    skipped += 1
            except Exception:
                skipped += 1
        if skipped:
            print(f"    ⚠ Pominięto {skipped} nieprawidłowych geometrii")
        raw["features"] = features
        gdf = gpd.GeoDataFrame.from_features(features)

    # Napraw złe geometrie też po wczytaniu
    bad = ~gdf.geometry.is_valid
    if bad.any():
        gdf.loc[bad, "geometry"] = gdf.loc[bad, "geometry"].buffer(0)

    # Pomiń None i puste geometrie
    gdf = gdf[gdf.geometry.notna()]
    gdf = gdf[~gdf.geometry.is_empty]

    gdf = gdf.set_crs(CRS_GEO) if gdf.crs is None else gdf.to_crs(CRS_GEO)
    return gdf

def length_in_hex(poly_pl, gdf_pl) -> float:
    if gdf_pl is None or len(gdf_pl) == 0:
        return 0.0
    try:
        hits = gdf_pl[gdf_pl.geometry.intersects(poly_pl)]
        if len(hits) == 0:
            return 0.0
        return float(hits.geometry.intersection(poly_pl).length.sum())
    except:
        return 0.0

def count_in_hex(poly_pl, gdf_pl) -> int:
    if gdf_pl is None or len(gdf_pl) == 0:
        return 0
    try:
        return int(gdf_pl.geometry.within(poly_pl).sum())
    except:
        return 0

def generate_hex_grid(bbox):
    poly = LatLngPoly([
        (bbox["lat_max"], bbox["lon_min"]),
        (bbox["lat_max"], bbox["lon_max"]),
        (bbox["lat_min"], bbox["lon_max"]),
        (bbox["lat_min"], bbox["lon_min"]),
    ])
    return list(h3.polygon_to_cells(poly, H3_RES))

def hex_to_shape(hid):
    boundary = h3.cell_to_boundary(hid)
    return Polygon([(lon, lat) for lat, lon in boundary])

# ── GENERUJ HEXAGONY PER MIASTO ───────────────────────────────────────────────
all_hex_stats = {}

for city_name, cfg in CITIES.items():
    print(f"\n{'='*55}")
    print(f"  {city_name}")
    print(f"{'='*55}")

    # Kraków ma już hexagony policzone
    if cfg["hexagons_file"] and Path(cfg["hexagons_file"]).exists():
        print(f"  ✓ Wczytuję gotowe hexagony Krakowa ...")
        hex_gdf = load_gdf(cfg["hexagons_file"])
        cycling_pl = load_gdf(cfg["cycling_file"])
        if cycling_pl is not None:
            cycling_pl = cycling_pl.to_crs(CRS_PL)

        # Zbierz podstawowe statystyki z gotowych hexagonów
        rows = []
        for _, row in hex_gdf.iterrows():
            rows.append({
                "hex_id":      row.get("hex_id", ""),
                "cycling_len": row.get("cycling_len", 0),
                "racks_cnt":   row.get("racks_cnt", 0),
                "has_cycling": (row.get("cycling_len", 0) > 0),
            })
        df = pd.DataFrame(rows)

    else:
        # Wczytaj dane
        print(f"  Wczytuję dane ...")
        cycling_gdf = load_gdf(cfg["cycling_file"])
        racks_gdf   = load_gdf(cfg["racks_file"])

        if cycling_gdf is None:
            print(f"  ✗ Brak cycling_{city_name.lower()}.geojson w stats/")
            continue

        cycling_pl = cycling_gdf.to_crs(CRS_PL) if cycling_gdf is not None else None
        racks_pl   = racks_gdf.to_crs(CRS_PL)   if racks_gdf   is not None else None

        print(f"  ✓ Ścieżki: {len(cycling_gdf)} segmentów")
        if racks_gdf is not None:
            print(f"  ✓ Stojaki: {len(racks_gdf)}")

        # Generuj siatkę H3
        print(f"  Generuję siatkę H3 res={H3_RES} ...")
        hex_ids = generate_hex_grid(cfg["bbox"])
        print(f"  → {len(hex_ids)} hexagonów w bbox")

        # Analiza
        print(f"  Liczę wskaźniki ...")
        rows = []
        for i, hid in enumerate(hex_ids):
            if i % 500 == 0:
                print(f"    [{i:5d}/{len(hex_ids)}] {i/len(hex_ids)*100:.0f}%")

            poly_geo = hex_to_shape(hid)
            tmp      = gpd.GeoDataFrame(geometry=[poly_geo], crs=CRS_GEO).to_crs(CRS_PL)
            poly_pl  = tmp.geometry.iloc[0]

            cycling_len = length_in_hex(poly_pl, cycling_pl)
            racks_cnt   = count_in_hex(poly_pl, racks_pl)

            # Filtr — tylko hexy z jakąś ścieżką lub stojakami
            if cycling_len == 0 and racks_cnt == 0:
                continue

            rows.append({
                "hex_id":      hid,
                "cycling_len": cycling_len,
                "racks_cnt":   racks_cnt,
                "has_cycling": cycling_len > 0,
                "geometry":    poly_geo,
            })

        df = pd.DataFrame(rows)

        # Eksport hexagonów
        if len(df) > 0:
            out_path = STATS / f"hexagons_{city_name.lower()}.geojson"
            gdf_out  = gpd.GeoDataFrame(df, crs=CRS_GEO)
            gdf_out.to_file(out_path, driver="GeoJSON")
            print(f"  → Zapisano {out_path.name} ({len(df)} aktywnych hexów)")

    if len(df) == 0:
        print(f"  ! Brak danych hexagonów")
        continue

    # ── STATYSTYKI PER MIASTO ─────────────────────────────────────────────────
    s = {"city": city_name}

    # Ścieżki z pliku źródłowego
    cyc_src = load_gdf(cfg["cycling_file"])
    if cyc_src is not None:
        cyc_src_pl   = cyc_src.to_crs(CRS_PL)
        total_len_m  = cyc_src_pl.geometry.length.sum()
        total_len_km = total_len_m / 1000
        n_seg        = len(cyc_src_pl)
        seg_lens     = cyc_src_pl.geometry.length

        s["cycling_total_km"]          = round(total_len_km, 1)
        s["cycling_n_segments"]        = n_seg
        s["cycling_avg_segment_m"]     = round(seg_lens.mean(), 0)
        s["cycling_median_segment_m"]  = round(seg_lens.median(), 0)
        s["cycling_std_segment_m"]     = round(seg_lens.std(), 0)
        s["cycling_density_km_km2"]    = round(total_len_km / cfg["area_km2"], 3)
        s["cycling_km_per_1000pop"]    = round(total_len_km / cfg["population"] * 1000, 3)

        print(f"\n  Ścieżki rowerowe:")
        print(f"    Łącznie:          {total_len_km:.1f} km")
        print(f"    Gęstość:          {s['cycling_density_km_km2']:.3f} km/km²")
        print(f"    / 1000 mieszk.:   {s['cycling_km_per_1000pop']:.3f} km")
        print(f"    Śr. segment:      {s['cycling_avg_segment_m']:.0f} m")
        print(f"    Med. segment:     {s['cycling_median_segment_m']:.0f} m")
        print(f"    Odch. std.:       {s['cycling_std_segment_m']:.0f} m")

    # Stojaki
    rack_src = load_gdf(cfg["racks_file"])
    if rack_src is not None:
        n_racks = len(rack_src)
        s["racks_total"]       = n_racks
        s["racks_per_1000pop"] = round(n_racks / cfg["population"] * 1000, 2)
        if s.get("cycling_total_km"):
            s["racks_per_km_path"] = round(n_racks / s["cycling_total_km"], 1)
        print(f"\n  Stojaki:")
        print(f"    Łącznie:          {n_racks}")
        print(f"    / 1000 mieszk.:   {s['racks_per_1000pop']:.2f}")

    # Hexagony — pokrycie
    total_hex    = len(df)
    covered_hex  = df["has_cycling"].sum()
    covered_pct  = covered_hex / total_hex * 100

    # Długości ścieżek per hex (tylko hexy ze ścieżką)
    with_cyc = df[df["has_cycling"]]["cycling_len"]

    s["hex_total"]             = total_hex
    s["hex_covered_pct"]       = round(covered_pct, 1)
    s["hex_cycling_avg_m"]     = round(with_cyc.mean(), 0) if len(with_cyc) > 0 else 0
    s["hex_cycling_median_m"]  = round(with_cyc.median(), 0) if len(with_cyc) > 0 else 0
    s["hex_cycling_std_m"]     = round(with_cyc.std(), 0) if len(with_cyc) > 0 else 0
    s["hex_racks_avg"]         = round(df["racks_cnt"].mean(), 2)
    s["hex_racks_std"]         = round(df["racks_cnt"].std(), 2)
    s["area_km2"]              = cfg["area_km2"]
    s["population"]            = cfg["population"]

    print(f"\n  Hexagony (H3 res={H3_RES}):")
    print(f"    Łącznie (aktywne): {total_hex}")
    print(f"    Ze ścieżką:        {covered_hex} ({covered_pct:.1f}%)")
    print(f"    Śr. dł./hex:       {s['hex_cycling_avg_m']:.0f} m")
    print(f"    Med. dł./hex:      {s['hex_cycling_median_m']:.0f} m")
    print(f"    Odch. std./hex:    {s['hex_cycling_std_m']:.0f} m")
    print(f"    Śr. stojaków/hex:  {s['hex_racks_avg']:.2f}")

    all_hex_stats[city_name] = s

# ── TABELA PORÓWNAWCZA ────────────────────────────────────────────────────────
cities = ["Kraków", "Warszawa", "Amsterdam"]

print(f"\n\n{'='*70}")
print(f"  TABELA PORÓWNAWCZA — H3 res={H3_RES} (~174m hexagony)")
print(f"{'='*70}")

metrics = [
    # (label, key, higher_is_better)
    ("─── SIEĆ ŚCIEŻEK ROWEROWYCH ───", None, None),
    ("Łączna długość [km]",             "cycling_total_km",         True),
    ("Liczba segmentów",                "cycling_n_segments",       True),
    ("Śr. długość segmentu [m]",        "cycling_avg_segment_m",    None),
    ("Med. długość segmentu [m]",       "cycling_median_segment_m", None),
    ("Odch. std. segmentu [m]",         "cycling_std_segment_m",    None),
    ("Gęstość sieci [km/km²]",          "cycling_density_km_km2",   True),
    ("km na 1000 mieszkańców",          "cycling_km_per_1000pop",   True),
    ("─── STOJAKI ───",                 None, None),
    ("Łącznie stojaków",                "racks_total",              True),
    ("Stojaków / 1000 mieszk.",         "racks_per_1000pop",        True),
    ("Stojaków / km ścieżki",           "racks_per_km_path",        True),
    ("─── ANALIZA HEXAGONALNA (H3) ──", None, None),
    ("Aktywnych hexagonów",             "hex_total",                None),
    ("Hexy ze ścieżką [%]",             "hex_covered_pct",          True),
    ("Śr. dł. ścieżki / hex [m]",       "hex_cycling_avg_m",        True),
    ("Med. dł. ścieżki / hex [m]",      "hex_cycling_median_m",     True),
    ("Odch. std. / hex [m]",            "hex_cycling_std_m",        None),
    ("Śr. stojaków / hex",              "hex_racks_avg",            True),
    ("Odch. std. stojaków / hex",       "hex_racks_std",            None),
]

def fmt(v, dec=2):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{dec}f}"
    if isinstance(v, int) and v > 10000:
        return f"{v:,}".replace(",", " ")
    return str(v)

print(f"\n  {'Wskaźnik':<38} {'Kraków':>10} {'Warszawa':>10} {'Amsterdam':>10}")
print(f"  {'-'*38} {'-'*10} {'-'*10} {'-'*10}")

for label, key, higher_is_better in metrics:
    if key is None:
        print(f"\n  {label}")
        continue

    vals = [all_hex_stats.get(c, {}).get(key) for c in cities]
    strs = [fmt(v) for v in vals]

    # Oznacz najlepszą wartość ★
    if higher_is_better is not None:
        num = [(i, v) for i, v in enumerate(vals) if v is not None]
        if num:
            best_i = max(num, key=lambda x: x[1] if higher_is_better else -x[1])[0]
            strs[best_i] += "★"

    print(f"  {label:<38} {strs[0]:>10} {strs[1]:>10} {strs[2]:>10}")

print(f"\n  ★ = najlepsza wartość w kategorii")

# ── ZAPISZ PLIKI ──────────────────────────────────────────────────────────────
print(f"\n\n💾 Zapisuję wyniki do stats/ ...")

for city, s in all_hex_stats.items():
    fname = f"stats_{city.lower().replace('ó','o').replace('ś','s')}.json"
    p = STATS / fname
    with open(p, "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, indent=2)
    print(f"  → {fname}")

# CSV
csv_rows = []
for label, key, _ in metrics:
    if key is None:
        continue
    row = {"wskaznik": label}
    for c in cities:
        row[c] = all_hex_stats.get(c, {}).get(key)
    csv_rows.append(row)

df_csv = pd.DataFrame(csv_rows)
csv_p  = STATS / "porownanie_miast.csv"
df_csv.to_csv(csv_p, index=False, encoding="utf-8-sig")
print(f"  → porownanie_miast.csv")

print(f"""
✅ Gotowe!
   stats/stats_krakow.json
   stats/stats_warszawa.json
   stats/stats_amsterdam.json
   stats/porownanie_miast.csv
   stats/hexagons_warszawa.geojson
   stats/hexagons_amsterdam.geojson
""")