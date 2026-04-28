"""
optimizer.py — v8 FULL
Poprawiona logika wagowania krawędzi:

  Krawędź jest TAŃSZA (preferowana przez Dijkstrę) gdy:
    - Istniejąca ścieżka rowerowa → BONUS_EXISTING = 0.1 (priorytet podłączenia)
    - Teren zielony               → BONUS_GREEN = 0.5    (chcemy przez zieleń)
    - Wysoki hałas                → BONUS_NOISE_HIGH = 0.6 (redukujemy hałas roweram)
    - Średni hałas                → BONUS_NOISE_MED = 0.8  (mniejszy priorytet)

  NIE ma już kar za hałas — tam chcemy budować!

Bufory:
  BUFFER_CYCLING_M = 15  — ciasny, tylko faktyczne nakładanie
  BUFFER_GREEN_M   = 50  — normalny, bliskość zieleni
  BUFFER_NOISE_M   = 0   — bezpośrednie przecięcie ze strefą hałasu

Smart connectors:
  - Wpina końce nowych segmentów w istniejącą sieć
  - Max MAX_CONNECTOR_M metrów
  - Nie zawraca (iloczyn skalarny > 0)
  - Nie tworzy pętli (connector < długość segmentu)
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import geopandas as gpd
import pandas as pd
import networkx as nx
import osmnx as ox
from shapely.geometry import LineString, Point
from shapely.ops import linemerge, nearest_points
from pathlib import Path

BASE   = Path(__file__).parent
DATA   = BASE / "data"
OUTPUT = BASE / "output"
OUTPUT.mkdir(exist_ok=True)

CRS_GEO = "EPSG:4326"
CRS_PL  = "EPSG:2180"

# Wagi krawędzi — im mniejszy mnożnik tym tańsza (preferowana) krawędź
BONUS_EXISTING   = 0.1   # istniejąca ścieżka → bardzo tania (podłączenie do sieci)
BONUS_GREEN      = 0.5   # teren zielony → tańsza (chcemy przez zieleń)
BONUS_NOISE_HIGH = 0.6   # wysoki hałas → tańsza (redukujemy hałas rowerami)
BONUS_NOISE_MED  = 0.8   # średni hałas → trochę tańsza

# Bufory — osobne dla każdej warstwy
BUFFER_CYCLING_M = 15    # ciasny — tylko faktyczne pokrycie ścieżką
BUFFER_GREEN_M   = 50    # normalny — bliskość zieleni
BUFFER_NOISE_M   = 0     # bezpośrednie przecięcie ze strefą hałasu

TOP_N_CLUSTERS    = 15
MIN_NEW_SEGMENT_M = 150   # nowe odcinki krótsze = szum, pomijamy
MAX_CONNECTOR_M   = 400   # max długość smart connectora

# ── LOAD ──────────────────────────────────────────────────────────────────────
print("📂 Wczytuję dane ...")

def load(name, required=False):
    for p in [OUTPUT / f"{name}.geojson", DATA / f"{name}.geojson"]:
        if p.exists():
            gdf = gpd.read_file(p)
            gdf = gdf.set_crs(CRS_GEO) if gdf.crs is None else gdf.to_crs(CRS_GEO)
            print(f"  ✓ {name}: {len(gdf)} feat.")
            return gdf
    if required:
        raise FileNotFoundError(f"Brak {name}.geojson!")
    print(f"  ~ {name}: brak (opcjonalne)")
    return None

def to_pl(gdf):
    return gdf.to_crs(CRS_PL) if gdf is not None else None

clusters  = load("clusters",      required=True)
cycling   = load("cycling_paths", required=True)
noise_gdf = load("noise")
green_gdf = load("green_areas")

clusters_pl      = to_pl(clusters)
cycling_pl       = to_pl(cycling)
noise_pl         = to_pl(noise_gdf)
green_pl         = to_pl(green_gdf)

print("  Buduję unię istniejących ścieżek ...")
cycling_union_pl = cycling_pl.geometry.unary_union

# ── SMART CONNECTOR HELPER ────────────────────────────────────────────────────
def smart_connector(seg_line: LineString, cycling_union, max_m: float):
    """
    Wpina końce nowego segmentu w istniejącą sieć rowerową.
    Warunki:
      1. Endpoint nie jest już na sieci (dist > 1m)
      2. Odległość do sieci < max_m
      3. Connector krótszy niż sam segment (bez pętli)
      4. Connector nie zawraca (iloczyn skalarny > 0)
    """
    connectors = []
    coords  = list(seg_line.coords)
    seg_len = seg_line.length

    endpoints = [
        ("start", Point(coords[0]),  Point(coords[1])  if len(coords) > 1 else None),
        ("end",   Point(coords[-1]), Point(coords[-2]) if len(coords) > 1 else None),
    ]

    for side, endpoint, neighbor in endpoints:
        dist = cycling_union.distance(endpoint)
        if dist < 1.0:
            continue   # już na sieci
        if dist > max_m:
            continue   # za daleko
        if dist >= seg_len:
            continue   # connector dłuższy niż segment = pętla

        pt_on_cycling = nearest_points(endpoint, cycling_union)[1]

        # Sprawdź czy connector nie zawraca
        if neighbor is not None:
            vx_conn = pt_on_cycling.x - endpoint.x
            vy_conn = pt_on_cycling.y - endpoint.y
            vx_seg  = neighbor.x - endpoint.x
            vy_seg  = neighbor.y - endpoint.y
            dot = vx_conn * vx_seg + vy_conn * vy_seg
            if dot < 0:
                continue   # zawracałby

        connector = LineString([
            (endpoint.x, endpoint.y),
            (pt_on_cycling.x, pt_on_cycling.y)
        ])
        if connector.length >= 1.0:
            connectors.append(connector)

    return connectors

# ── GRAF OSM ──────────────────────────────────────────────────────────────────
print("\n📂 Wczytuję graf OSM ...")
gml = DATA / "osm_streets_krakow.graphml"
if not gml.exists():
    gml = DATA / "osm_streets_4000m.graphml"
G = ox.load_graphml(gml)
G = ox.project_graph(G, to_crs=CRS_PL)
print(f"  ✓ Graf: {len(G.nodes)} węzłów, {len(G.edges)} krawędzi")

# ── KRAWĘDZIE ─────────────────────────────────────────────────────────────────
print("\n⚙️  Buduję GeoDataFrame krawędzi ...")
edges_raw = ox.graph_to_gdfs(G, nodes=False).to_crs(CRS_PL)
edges_gdf = edges_raw[["geometry","length"]].copy().reset_index()
edges_gdf["length"] = edges_gdf["length"].fillna(100).astype(float)
edges_gdf["row_id"] = edges_gdf.index
print(f"  ✓ {len(edges_gdf)} krawędzi")

# ── SPATIAL JOIN — osobne bufory dla każdej warstwy ───────────────────────────
def sjoin_flag(edges, other_gdf, buf_m, label):
    print(f"  Spatial join: {label} (bufor={buf_m}m) ...")
    buf = other_gdf.copy()
    if buf_m > 0:
        buf["geometry"] = other_gdf.geometry.buffer(buf_m)
    buf = buf[["geometry"]].reset_index(drop=True)
    joined = gpd.sjoin(edges[["row_id","geometry"]], buf, how="left", predicate="intersects")
    hit_ids = set(joined.loc[joined["index_right"].notna(), "row_id"])
    return edges["row_id"].isin(hit_ids)

# Ścieżki — ciasny 15m, tylko faktyczne pokrycie
edges_gdf["has_cycling"] = sjoin_flag(edges_gdf, cycling_pl, BUFFER_CYCLING_M, "ścieżki rowerowe")

# Zieleń — 50m, bliskość
if green_pl is not None:
    edges_gdf["has_green"] = sjoin_flag(edges_gdf, green_pl, BUFFER_GREEN_M, "zieleń")
else:
    edges_gdf["has_green"] = False
    print("  ~ zieleń: brak")

# Hałas — bezpośrednie przecięcie, 2 poziomy
if noise_pl is not None:
    nh = noise_pl[noise_pl["noise_level"] >= 6][["geometry"]].reset_index(drop=True)
    nm = noise_pl[(noise_pl["noise_level"] >= 3) & (noise_pl["noise_level"] < 6)][["geometry"]].reset_index(drop=True)
    edges_gdf["noise_high"] = sjoin_flag(edges_gdf, nh, BUFFER_NOISE_M, "hałas wysoki (≥6)") if len(nh) > 0 else False
    edges_gdf["noise_med"]  = sjoin_flag(edges_gdf, nm, BUFFER_NOISE_M, "hałas średni (3-5)") if len(nm) > 0 else False
else:
    edges_gdf["noise_high"] = False
    edges_gdf["noise_med"]  = False
    print("  ~ hałas: brak")

print(f"  ✓ Ze ścieżką (15m):     {edges_gdf['has_cycling'].sum()}")
print(f"  ✓ Przy zieleni (50m):   {edges_gdf['has_green'].sum()}")
print(f"  ✓ Wysoki hałas (≥6):    {edges_gdf['noise_high'].sum()}")
print(f"  ✓ Średni hałas (3-5):   {edges_gdf['noise_med'].sum()}")

# ── WAGI ──────────────────────────────────────────────────────────────────────
print("\n⚙️  Przypisuję wagi krawędziom ...")

def calc_weight(row):
    cost = float(row["length"])

    # Istniejąca ścieżka → bardzo tania (priorytet podłączenia do sieci)
    if row["has_cycling"]:
        cost *= BONUS_EXISTING

    # Zieleń → tańsza (chcemy prowadzić trasy przez parki i lasy)
    if row["has_green"]:
        cost *= BONUS_GREEN

    # Hałas → tańsza (chcemy tam budować ścieżki — redukcja hałasu)
    if row["noise_high"]:
        cost *= BONUS_NOISE_HIGH
    elif row["noise_med"]:
        cost *= BONUS_NOISE_MED

    return cost

edges_gdf["weight"] = edges_gdf.apply(calc_weight, axis=1)

weight_dict = {(row["u"], row["v"], row["key"]): row["weight"] for _, row in edges_gdf.iterrows()}
flags_dict  = {(row["u"], row["v"], row["key"]): row           for _, row in edges_gdf.iterrows()}

for u, v, k, data in G.edges(keys=True, data=True):
    G[u][v][k]["weight"] = float(weight_dict.get((u,v,k), data.get("length",100) or 100))

print("  ✓ Wagi przypisane")
print(f"    Istniejąca ścieżka → ×{BONUS_EXISTING} (priorytet podłączenia)")
print(f"    Teren zielony      → ×{BONUS_GREEN} (preferowana trasa)")
print(f"    Wysoki hałas       → ×{BONUS_NOISE_HIGH} (redukcja hałasu roweram)")
print(f"    Średni hałas       → ×{BONUS_NOISE_MED}")

# ── TOP KLASTRY ───────────────────────────────────────────────────────────────
print(f"\n🎯 TOP {TOP_N_CLUSTERS} klastrów ...")
top = clusters_pl.nsmallest(TOP_N_CLUSTERS, "rank").copy()
top["centroid"] = top.geometry.centroid

cluster_nodes = []
for _, row in top.iterrows():
    c   = row["centroid"]
    nid = ox.nearest_nodes(G, c.x, c.y)
    cluster_nodes.append({
        "rank":    int(row["rank"]),
        "label":   row["label"],
        "priority":row["priority"],
        "score":   float(row["need_score"]),
        "node_id": nid,
    })
    print(f"  #{row['rank']} {row['label']} → węzeł {nid}")

# ── DIJKSTRA + FILTRACJA + SMART CONNECTORS ───────────────────────────────────
print(f"\n🛤️  Dijkstra + filtracja ({MIN_NEW_SEGMENT_M}m) + smart connectors ({MAX_CONNECTOR_M}m) ...")

def save_segment(coords, segments, min_len):
    if len(coords) >= 2:
        line = LineString(coords)
        if line.length >= min_len:
            segments.append(line)

routes = []
done   = set()
total_connectors = 0

for i, src in enumerate(cluster_nodes):
    for j, dst in enumerate(cluster_nodes):
        if i >= j:
            continue
        key = (min(src["rank"], dst["rank"]), max(src["rank"], dst["rank"]))
        if key in done:
            continue
        done.add(key)

        try:
            path = nx.shortest_path(G, src["node_id"], dst["node_id"], weight="weight")
        except nx.NetworkXNoPath:
            print(f"  ✗ Brak ścieżki #{src['rank']} ↔ #{dst['rank']}")
            continue

        new_segments       = []
        current_new_coords = []
        all_coords         = []
        total_len = 0.0
        new_len   = 0.0
        green_len = 0.0
        noise_len = 0.0

        for ki in range(len(path) - 1):
            u, v = path[ki], path[ki+1]
            ed   = list(G.get_edge_data(u, v).values())[0]

            pts = list(ed["geometry"].coords) if "geometry" in ed else [
                (G.nodes[u]["x"], G.nodes[u]["y"]),
                (G.nodes[v]["x"], G.nodes[v]["y"])
            ]
            seg = float(ed.get("length", 0) or 0)
            total_len += seg

            if all_coords:
                all_coords.extend(pts[1:])
            else:
                all_coords.extend(pts)

            flag        = flags_dict.get((u, v, 0))
            is_existing = flag["has_cycling"] if flag is not None else False
            is_green    = flag["has_green"]    if flag is not None else False
            is_noise    = (flag["noise_high"] or flag["noise_med"]) if flag is not None else False

            if is_existing:
                # Segment istniejący → zapisz poprzedni nowy ciąg
                save_segment(current_new_coords, new_segments, MIN_NEW_SEGMENT_M)
                current_new_coords = []
            else:
                # Segment nowy → dodaj do bieżącego ciągu
                if current_new_coords:
                    current_new_coords.extend(pts[1:])
                else:
                    current_new_coords.extend(pts)
                new_len += seg
                if is_green: green_len += seg
                if is_noise: noise_len += seg

        save_segment(current_new_coords, new_segments, MIN_NEW_SEGMENT_M)

        if not new_segments:
            print(f"  ~ #{src['rank']} ↔ #{dst['rank']}: brak nowych odcinków ≥{MIN_NEW_SEGMENT_M}m")
            continue

        # Smart connectors — wpięcie w istniejącą sieć
        connectors = []
        for seg_line in new_segments:
            conns = smart_connector(seg_line, cycling_union_pl, MAX_CONNECTOR_M)
            connectors.extend(conns)
            total_connectors += len(conns)

        all_new = new_segments + connectors
        merged  = linemerge(all_new) if len(all_new) > 1 else all_new[0]

        full_line  = LineString(all_coords) if len(all_coords) >= 2 else merged
        conn_len   = sum(c.length for c in connectors)
        ex_pct     = round((1 - new_len / max(total_len, 1)) * 100, 1)
        grn_pct    = round(green_len / max(new_len, 1) * 100, 1)
        noise_pct  = round(noise_len / max(new_len, 1) * 100, 1)
        label      = f"Klaster #{src['rank']} ↔ Klaster #{dst['rank']}"

        routes.append({
            "label":         label,
            "from_cluster":  src["rank"],
            "to_cluster":    dst["rank"],
            "from_label":    src["label"],
            "to_label":      dst["label"],
            "total_len_m":   round(total_len),
            "new_len_m":     round(new_len),
            "connector_m":   round(conn_len),
            "n_connectors":  len(connectors),
            "existing_pct":  ex_pct,
            "green_pct":     grn_pct,
            "noise_pct":     noise_pct,
            "n_segments":    len(new_segments),
            "priority":      src["priority"],
            "geometry":      merged,
            "full_geometry": full_line,
        })
        print(f"  ✓ {label}: nowe={new_len/1000:.2f}km "
              f"conn={len(connectors)}({conn_len:.0f}m) "
              f"zieleń={grn_pct:.0f}% hałas={noise_pct:.0f}%")

# ── EKSPORT ───────────────────────────────────────────────────────────────────
print(f"\n💾 Eksportuję {len(routes)} tras (connectorów: {total_connectors}) ...")

if routes:
    gdf_new = gpd.GeoDataFrame(
        [{k: v for k, v in r.items() if k != "full_geometry"} for r in routes],
        crs=CRS_PL
    ).to_crs(CRS_GEO)
    out1 = OUTPUT / "proposed_routes.geojson"
    gdf_new.to_file(out1, driver="GeoJSON")
    print(f"  → proposed_routes.geojson ({out1.stat().st_size/1024:.0f} KB) — nowe + connectors")

    gdf_full = gpd.GeoDataFrame(
        [{"label": r["label"], "from_cluster": r["from_cluster"],
          "to_cluster": r["to_cluster"], "total_len_m": r["total_len_m"],
          "new_len_m": r["new_len_m"], "connector_m": r["connector_m"],
          "existing_pct": r["existing_pct"], "green_pct": r["green_pct"],
          "noise_pct": r["noise_pct"], "priority": r["priority"],
          "geometry": r["full_geometry"]}
         for r in routes],
        crs=CRS_PL
    ).to_crs(CRS_GEO)
    out2 = OUTPUT / "proposed_routes_full.geojson"
    gdf_full.to_file(out2, driver="GeoJSON")
    print(f"  → proposed_routes_full.geojson ({out2.stat().st_size/1024:.0f} KB) — pełne trasy")

    total_new_km  = sum(r["new_len_m"]   for r in routes) / 1000
    total_conn_km = sum(r["connector_m"] for r in routes) / 1000
    print(f"\n📊 Podsumowanie ({len(routes)} tras):")
    print(f"  Nowych odcinków: {total_new_km:.2f} km")
    print(f"  Connectorów:     {total_conn_km:.2f} km")
    print(f"  {'Trasa':<40} {'nowe km':>8} {'conn':>5} {'zieleń%':>9} {'hałas%':>7}")
    print(f"  {'-'*40} {'-'*8} {'-'*5} {'-'*9} {'-'*7}")
    for r in routes:
        print(f"  {r['label']:<40} {r['new_len_m']/1000:>7.2f}  "
              f"{r['n_connectors']:>4}  {r['green_pct']:>8.1f}%  {r['noise_pct']:>6.1f}%")
else:
    print("  ! Brak tras — zmniejsz MIN_NEW_SEGMENT_M lub TOP_N_CLUSTERS")

print(f"""
✅ Gotowe!
   proposed_routes.geojson      — nowe odcinki + smart connectors
   proposed_routes_full.geojson — pełne trasy (kontekst)

   Logika wagowania krawędzi:
   Istniejąca ścieżka → ×{BONUS_EXISTING}  (priorytet podłączenia, bufor {BUFFER_CYCLING_M}m)
   Teren zielony      → ×{BONUS_GREEN}  (preferowane trasy, bufor {BUFFER_GREEN_M}m)
   Wysoki hałas (≥6)  → ×{BONUS_NOISE_HIGH}  (BONUS — redukujemy hałas rowerami!)
   Średni hałas (3-5) → ×{BONUS_NOISE_MED}  (mniejszy bonus)

   Smart connector:
   ✓ Max {MAX_CONNECTOR_M}m do istniejącej sieci
   ✓ Nie dłuższy niż sam segment
   ✓ Nie zawraca (iloczyn skalarny > 0)
""")