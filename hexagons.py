"""
hexagons.py — v9 FULL
Poprawiona logika wszystkich składowych NEED_SCORE:

  dist_cycling  — odległość euklidesowa do ścieżki rowerowej
                  (dalej = wyższy need, bo tam brakuje infrastruktury)
  stops_cnt     — gęstość przystanków komunikacji
                  (więcej = wyższy need, bo popyt multimodalny)
  racks_cnt     — gęstość stojaków rowerowych
                  (więcej stojaków = ludzie CHCĄ jeździć = wyższy need)
  infra_cnt     — infrastruktura ZTP (punkty rowerowe)
                  (więcej = aktywność rowerowa = wyższy need)
  noise_max     — MAKSYMALNY poziom hałasu w hexie (nie średnia!)
                  (wyższy hałas = chcemy tam wjechać = redukcja hałasu)
  green_bonus   — bliskość terenów zielonych
                  (bliżej zieleni = atrakcyjniejsza trasa = wyższy need)
  counter_prox  — bliskość licznika rowerowego
                  (bliżej licznika = istniejący popyt = wyższy need)
  smog_pm10     — zanieczyszczenie powietrza PM10
                  (wyższy smog = rower zamiast auta = wyższy need)
  poi_cnt       — punkty zainteresowania
                  (więcej POI = cele podróży = wyższy need)

Filtr miejski: hex musi mieć ulicę LUB przystanek LUB stojaki LUB POI
MinMaxScaler + DBSCAN + Feature Importance per klaster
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
from shapely.ops import unary_union
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import DBSCAN
from pathlib import Path

BASE   = Path(__file__).parent
OUTPUT = BASE / "output"
OUTPUT.mkdir(exist_ok=True)

H3_RES        = 9
CRS_GEO       = "EPSG:4326"
CRS_PL        = "EPSG:2180"

MAX_CYCLING_M = 5000
MAX_COUNTER_M = 870
MAX_SMOG_M    = 3000
MAX_GREEN_M   = 1000

MIN_STOPS = 1
MIN_RACKS = 2
MIN_POI   = 1

DBSCAN_EPS_M       = 400
DBSCAN_MIN_SAMPLES = 3
DBSCAN_SCORE_MIN   = 0.60

KRAKOW_BBOX = {
    "lat_min": 49.97, "lat_max": 50.12,
    "lon_min": 19.80, "lon_max": 20.17,
}

# Wagi NEED_SCORE — suma = 1.00
WEIGHTS = {
    "cycling_need": 0.22,
    "stops":        0.12,
    "racks":        0.12,
    "infra":        0.08,
    "noise":        0.12,
    "green_bonus":  0.10,
    "counter":      0.10,
    "smog":         0.08,
    "poi":          0.06,
}
assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9, f"Wagi={sum(WEIGHTS.values())}"

FEATURE_LABELS = {
    "cycling_need": "Brak ścieżek rowerowych",
    "stops":        "Gęstość przystanków",
    "racks":        "Stojaki rowerowe (popyt)",
    "infra":        "Infrastruktura ZTP",
    "noise":        "Redukcja hałasu",
    "green_bonus":  "Bliskość terenów zielonych",
    "counter":      "Ruch rowerowy (liczniki)",
    "smog":         "Zanieczyszczenie powietrza",
    "poi":          "Punkty zainteresowania",
}

# ── HELPERS ───────────────────────────────────────────────────────────────────
def normalize(s: pd.Series) -> pd.Series:
    mn, mx = s.min(), s.max()
    return pd.Series(0.0, index=s.index) if mx == mn else (s - mn) / (mx - mn)

def to_pl(gdf):
    return gdf.to_crs(CRS_PL)

def count_in_hex(poly_pl, gdf_pl) -> int:
    if gdf_pl is None or len(gdf_pl) == 0:
        return 0
    try:
        return int(gdf_pl.geometry.within(poly_pl).sum())
    except:
        return 0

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

def max_in_hex(poly_pl, gdf_pl, col: str) -> float:
    """Maksymalna wartość — liczy się najgorszy przypadek (np. hałas)."""
    if gdf_pl is None or len(gdf_pl) == 0:
        return 0.0
    try:
        hits = gdf_pl[gdf_pl.geometry.intersects(poly_pl)]
        return float(hits[col].max()) if len(hits) > 0 else 0.0
    except:
        return 0.0

def avg_in_hex(poly_pl, gdf_pl, col: str) -> float:
    if gdf_pl is None or len(gdf_pl) == 0:
        return 0.0
    try:
        hits = gdf_pl[gdf_pl.geometry.intersects(poly_pl)]
        return float(hits[col].mean()) if len(hits) > 0 else 0.0
    except:
        return 0.0

def dist_to_nearest(centroid_pl, gdf_pl, max_m: float) -> float:
    """Odległość euklidesowa √((x2-x1)²+(y2-y1)²) do najbliższego elementu."""
    if gdf_pl is None or len(gdf_pl) == 0:
        return max_m
    try:
        return float(min(gdf_pl.geometry.distance(centroid_pl).min(), max_m))
    except:
        return max_m

def nearest_val_if_close(centroid_pl, gdf_pl, col: str, max_m: float) -> float:
    if gdf_pl is None or len(gdf_pl) == 0:
        return 0.0
    try:
        dists = gdf_pl.geometry.distance(centroid_pl)
        if dists.min() > max_m:
            return 0.0
        return float(gdf_pl.loc[dists.idxmin(), col])
    except:
        return 0.0

def green_proximity(centroid_pl, green_pl, max_m: float) -> float:
    """Liniowy bonus bliskości zieleni: 1.0 przy zieleni → 0.0 w odl. max_m."""
    if green_pl is None or len(green_pl) == 0:
        return 0.0
    try:
        d = green_pl.geometry.distance(centroid_pl).min()
        return float(max(0.0, 1.0 - d / max_m))
    except:
        return 0.0

# ── WCZYTAJ DANE ──────────────────────────────────────────────────────────────
print("📂 Wczytuję warstwy ...")

def load(name, required=False):
    path = OUTPUT / f"{name}.geojson"
    if not path.exists():
        print(f"  {'✗' if required else '~'} {name}.geojson")
        return None, None
    gdf = gpd.read_file(path)
    gdf = gdf.set_crs(CRS_GEO) if gdf.crs is None else gdf.to_crs(CRS_GEO)
    print(f"  ✓ {name}: {len(gdf)} feat.")
    return gdf, to_pl(gdf)

cycling,  cycling_pl  = load("cycling_paths", required=True)
stops,    stops_pl    = load("stops",         required=True)
pois,     pois_pl     = load("pois",          required=True)
racks,    racks_pl    = load("bike_racks",    required=True)
infra,    infra_pl    = load("bike_infra")
noise,    noise_pl    = load("noise",         required=True)
green,    green_pl    = load("green_areas",   required=True)
streets,  streets_pl  = load("streets")
smog,     smog_pl     = load("smog")
counters, counters_pl = load("counters")

if cycling_pl is not None:
    cyc_ctr_pl = cycling_pl.copy()
    cyc_ctr_pl["geometry"] = cycling_pl.geometry.centroid
else:
    cyc_ctr_pl = None

# ── GENERUJ HEXAGONY ──────────────────────────────────────────────────────────
print(f"\n🔷 Generuję siatkę H3 res={H3_RES} (pełne pokrycie) ...")

krakow_poly = LatLngPoly([
    (KRAKOW_BBOX["lat_max"], KRAKOW_BBOX["lon_min"]),
    (KRAKOW_BBOX["lat_max"], KRAKOW_BBOX["lon_max"]),
    (KRAKOW_BBOX["lat_min"], KRAKOW_BBOX["lon_max"]),
    (KRAKOW_BBOX["lat_min"], KRAKOW_BBOX["lon_min"]),
])
hex_ids = list(h3.polygon_to_cells(krakow_poly, H3_RES))
print(f"  → {len(hex_ids)} hexagonów w bbox")

# ── ANALIZA KAŻDEGO HEXAGONU ──────────────────────────────────────────────────
print(f"\n⚙️  Liczę wskaźniki ...")

rows = []
for i, hid in enumerate(hex_ids):
    if i % 200 == 0:
        print(f"   [{i:4d}/{len(hex_ids)}] {i/len(hex_ids)*100:.0f}%")

    boundary = h3.cell_to_boundary(hid)
    poly_geo = Polygon([(lon, lat) for lat, lon in boundary])
    tmp      = gpd.GeoDataFrame(geometry=[poly_geo], crs=CRS_GEO).to_crs(CRS_PL)
    poly_pl  = tmp.geometry.iloc[0]
    centroid = poly_pl.centroid

    stops_cnt = count_in_hex(poly_pl, stops_pl)
    racks_cnt = count_in_hex(poly_pl, racks_pl)
    poi_cnt   = count_in_hex(poly_pl, pois_pl)

    # Filtr miejski — tylko tam gdzie są ulice lub aktywność miejska
    street_len = length_in_hex(poly_pl, streets_pl)
    if not (street_len > 0 or stops_cnt >= MIN_STOPS or
            racks_cnt >= MIN_RACKS or poi_cnt >= MIN_POI):
        continue

    # Ścieżki rowerowe
    cycling_len  = length_in_hex(poly_pl, cycling_pl)

    # Odległość euklidesowa do ścieżki
    # 0 jeśli hex ma ścieżkę, inaczej odległość (im dalej = wyższy need)
    dist_cycling = 0.0 if cycling_len > 0 else dist_to_nearest(
        centroid, cyc_ctr_pl, MAX_CYCLING_M
    )

    # Infrastruktura ZTP — aktywność rowerowa w okolicy
    infra_cnt = count_in_hex(poly_pl, infra_pl) if infra_pl is not None else 0

    # Hałas — MAX poziom (nie średnia — liczy się najgorszy przypadek)
    # Wyższy hałas = większa potrzeba ścieżki (redukcja hałasu przez rowery)
    noise_max = max_in_hex(poly_pl, noise_pl, "noise_level")

    # Zieleń — liniowy bonus bliskości (atrakcyjność trasy)
    g_bonus = green_proximity(centroid, green_pl, MAX_GREEN_M)

    # Liczniki rowerowe — istniejący popyt
    # Bliskość licznika = sygnał że tu już jeżdżą rowerzyści
    dist_counter = dist_to_nearest(
        centroid, counters_pl, MAX_COUNTER_M
    ) if counters_pl is not None else MAX_COUNTER_M

    counter_flow = avg_in_hex(poly_pl, counters_pl, "avg_3m") \
                   if counters_pl is not None else 0.0

    # Smog PM10 — rower zamiast auta = lepsza jakość powietrza
    smog_pm10 = nearest_val_if_close(
        centroid, smog_pl, "PM10", MAX_SMOG_M
    ) if smog_pl is not None else 0.0

    rows.append({
        "hex_id":       hid,
        "cycling_len":  cycling_len,
        "dist_cycling": dist_cycling,
        "dist_counter": dist_counter,
        "stops_cnt":    stops_cnt,
        "poi_cnt":      poi_cnt,
        "racks_cnt":    racks_cnt,
        "infra_cnt":    infra_cnt,
        "noise_max":    noise_max,
        "green_bonus":  g_bonus,
        "counter_flow": counter_flow,
        "smog_pm10":    smog_pm10,
        "cx":           centroid.x,
        "cy":           centroid.y,
        "geometry":     poly_geo,
    })

df = pd.DataFrame(rows).reset_index(drop=True)
print(f"\n  → Miejskich hexagonów: {len(df)}")

# ── MINMAXSCALER ──────────────────────────────────────────────────────────────
print("\n📊 MinMaxScaler + NEED_SCORE ...")

feature_cols = [
    "dist_cycling", "dist_counter", "stops_cnt", "poi_cnt",
    "racks_cnt", "infra_cnt", "noise_max", "smog_pm10", "counter_flow"
]
scaler = MinMaxScaler()
scaled = scaler.fit_transform(df[feature_cols])
scaled_df = pd.DataFrame(scaled, columns=[f"n_{c}" for c in feature_cols])
df = pd.concat([df, scaled_df], axis=1)

df["n_green_bonus"] = df["green_bonus"]   # już 0-1

# Cycling need: hex bez ścieżki + daleko = wysokie need
has_no_cycling       = (df["cycling_len"] == 0).astype(float)
df["n_cycling_need"] = np.maximum(has_no_cycling, df["n_dist_cycling"])

# Counter proximity: bliskość = wysoki popyt
df["n_counter_prox"] = 1.0 - df["n_dist_counter"]

# Składowe score — każda osobno (do feature importance)
df["score_cycling_need"] = WEIGHTS["cycling_need"] * df["n_cycling_need"]
df["score_stops"]        = WEIGHTS["stops"]        * df["n_stops_cnt"]
df["score_racks"]        = WEIGHTS["racks"]        * df["n_racks_cnt"]
df["score_infra"]        = WEIGHTS["infra"]        * df["n_infra_cnt"]
df["score_noise"]        = WEIGHTS["noise"]        * df["n_noise_max"]
df["score_green_bonus"]  = WEIGHTS["green_bonus"]  * df["n_green_bonus"]
df["score_counter"]      = WEIGHTS["counter"]      * df["n_counter_prox"]
df["score_smog"]         = WEIGHTS["smog"]         * df["n_smog_pm10"]
df["score_poi"]          = WEIGHTS["poi"]          * df["n_poi_cnt"]

df["need_score"] = (
    df["score_cycling_need"] + df["score_stops"]   +
    df["score_racks"]        + df["score_infra"]   +
    df["score_noise"]        + df["score_green_bonus"] +
    df["score_counter"]      + df["score_smog"]    +
    df["score_poi"]
)
df["need_score"] = MinMaxScaler().fit_transform(df[["need_score"]]).flatten()

def priority(s):
    if s >= 0.75: return "krytyczny"
    if s >= 0.50: return "wysoki"
    if s >= 0.25: return "średni"
    return "niski"

df["priority"] = df["need_score"].apply(priority)

# ── DBSCAN ────────────────────────────────────────────────────────────────────
print(f"\n🔵 DBSCAN (eps={DBSCAN_EPS_M}m, min={DBSCAN_MIN_SAMPLES}, próg={DBSCAN_SCORE_MIN}) ...")

high_mask = df["need_score"] >= DBSCAN_SCORE_MIN
df_high   = df[high_mask].copy()
print(f"   Hexagonów powyżej progu: {len(df_high)}")

df["cluster_id"]    = -1
df["cluster_label"] = "poza klastrem"

SCORE_COLS = {
    "cycling_need": "score_cycling_need",
    "stops":        "score_stops",
    "racks":        "score_racks",
    "infra":        "score_infra",
    "noise":        "score_noise",
    "green_bonus":  "score_green_bonus",
    "counter":      "score_counter",
    "smog":         "score_smog",
    "poi":          "score_poi",
}

cluster_rows = []

if len(df_high) >= DBSCAN_MIN_SAMPLES:
    coords     = df_high[["cx","cy"]].values
    db         = DBSCAN(eps=DBSCAN_EPS_M, min_samples=DBSCAN_MIN_SAMPLES).fit(coords)
    labels     = db.labels_
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise    = (labels == -1).sum()
    print(f"   → {n_clusters} klastrów, {n_noise} szum")

    df.loc[high_mask, "cluster_id"] = labels

    cluster_scores = {}
    for cid in set(labels):
        if cid == -1:
            continue
        mask = df["cluster_id"] == cid
        cluster_scores[cid] = df.loc[mask, "need_score"].mean()

    sorted_clusters = sorted(cluster_scores, key=cluster_scores.get, reverse=True)
    cluster_rank    = {cid: i+1 for i, cid in enumerate(sorted_clusters)}

    def cluster_label(row):
        cid = row["cluster_id"]
        if cid == -1:
            return "izolowany"
        rank  = cluster_rank.get(cid, 99)
        score = cluster_scores[cid]
        tier  = "KRYTYCZNY" if score >= 0.75 else "WYSOKI" if score >= 0.60 else "ŚREDNI"
        return f"Klaster #{rank} — {tier}"

    df["cluster_label"] = df.apply(cluster_label, axis=1)

    print(f"\n  📍 Klastry z feature importance:")
    for cid in sorted_clusters:
        mask     = df["cluster_id"] == cid
        n        = mask.sum()
        score    = cluster_scores[cid]
        rank     = cluster_rank[cid]

        fi       = {fk: float(df.loc[mask, col].mean()) for fk, col in SCORE_COLS.items()}
        fi_sorted = sorted(fi.items(), key=lambda x: x[1], reverse=True)
        total_fi  = sum(fi.values())

        print(f"    #{rank:2d} score={score:.3f} n={n:3d}")
        for fk, fv in fi_sorted[:3]:
            pct = fv / total_fi * 100 if total_fi > 0 else 0
            print(f"        {FEATURE_LABELS[fk]:<35} {pct:.1f}%")

        polys  = gpd.GeoSeries(df.loc[mask, "geometry"], crs=CRS_GEO)
        merged = unary_union(polys.values)
        pri    = "krytyczny" if score >= 0.75 else "wysoki" if score >= 0.60 else "średni"

        cluster_rows.append({
            "cluster_id":         int(cid),
            "rank":               rank,
            "need_score":         round(score, 4),
            "priority":           pri,
            "n_hexagons":         int(n),
            "label":              f"Klaster #{rank}",
            "feature_importance": json.dumps(
                {fk: round(fi[fk] / max(total_fi, 1e-9), 4) for fk in fi},
                ensure_ascii=False
            ),
            "top1_feature": FEATURE_LABELS[fi_sorted[0][0]],
            "top1_pct":     round(fi_sorted[0][1] / max(total_fi, 1e-9) * 100, 1),
            "top2_feature": FEATURE_LABELS[fi_sorted[1][0]] if len(fi_sorted) > 1 else "",
            "top2_pct":     round(fi_sorted[1][1] / max(total_fi, 1e-9) * 100, 1) if len(fi_sorted) > 1 else 0,
            "top3_feature": FEATURE_LABELS[fi_sorted[2][0]] if len(fi_sorted) > 2 else "",
            "top3_pct":     round(fi_sorted[2][1] / max(total_fi, 1e-9) * 100, 1) if len(fi_sorted) > 2 else 0,
            "geometry":     merged,
        })

# ── RANKING I EKSPORT ─────────────────────────────────────────────────────────
df = df.sort_values("need_score", ascending=False).reset_index(drop=True)
df["rank"]  = df.index + 1
df["top10"] = df["rank"] <= 10

print("\n  Rozkład priorytetów:")
vc = df["priority"].value_counts()
for p in ["krytyczny", "wysoki", "średni", "niski"]:
    if p in vc:
        bar = "█" * max(1, vc[p] // 5)
        print(f"    {p:<12} {vc[p]:>4}  {bar}")

print("\n💾 Zapisuję hexagons.geojson ...")
keep = [
    "hex_id","need_score","priority","rank","top10",
    "cluster_id","cluster_label",
    "cycling_len","dist_cycling","dist_counter",
    "stops_cnt","poi_cnt","racks_cnt","infra_cnt",
    "noise_max","green_bonus","counter_flow","smog_pm10",
    "geometry"
]
gdf_hex = gpd.GeoDataFrame(df[keep], crs=CRS_GEO)
gdf_hex.to_file(OUTPUT / "hexagons.geojson", driver="GeoJSON")
kb = (OUTPUT / "hexagons.geojson").stat().st_size / 1024
print(f"  → hexagons.geojson ({kb:.0f} KB, {len(gdf_hex)} feat.)")

print("\n💾 Zapisuję clusters.geojson ...")
if cluster_rows:
    gdf_cl = gpd.GeoDataFrame(cluster_rows, crs=CRS_GEO).sort_values("rank")
    gdf_cl.to_file(OUTPUT / "clusters.geojson", driver="GeoJSON")
    kb = (OUTPUT / "clusters.geojson").stat().st_size / 1024
    print(f"  → clusters.geojson ({kb:.0f} KB, {len(gdf_cl)} klastrów)")

print(f"""
✅ Gotowe! Wagi NEED_SCORE:
   {'Brak ścieżki + odległość':<30} {WEIGHTS['cycling_need']:.0%}
   {'Przystanki':<30} {WEIGHTS['stops']:.0%}
   {'Stojaki (popyt)':<30} {WEIGHTS['racks']:.0%}
   {'Infrastruktura ZTP':<30} {WEIGHTS['infra']:.0%}
   {'Redukcja hałasu (MAX)':<30} {WEIGHTS['noise']:.0%}
   {'Bliskość zieleni':<30} {WEIGHTS['green_bonus']:.0%}
   {'Ruch rowerowy (liczniki)':<30} {WEIGHTS['counter']:.0%}
   {'Smog PM10':<30} {WEIGHTS['smog']:.0%}
   {'Punkty zainteresowania':<30} {WEIGHTS['poi']:.0%}
""")