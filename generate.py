"""
generate.py — v10 FULL
Wszystkie warstwy:
  data/osm_streets_krakow.graphml → streets.geojson
  data/stops.geojson              → stops.geojson
  data/smog.geojson               → smog.geojson
  OSM online                      → buildings.geojson (centroidy)
  fetch_counters.py               → counters.geojson (osobny skrypt)
  hackathon_data:
    Ciagi_rowerowe/*.shp          → cycling_paths.geojson
    Stojaki_ZTP.geojson           → bike_racks.geojson
    Infrastruktura_rowerowa_ZTP   → bike_infra.geojson
    halas/0-7/*.geojson           → noise.geojson
    Zielen/PTLZ+PTTR+PTUT/*.shp  → green_areas.geojson
"""

import geopandas as gpd
import pandas as pd
import osmnx as ox
import requests
import urllib3
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry
from pathlib import Path

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
ox.settings.requests_timeout = 120

BASE   = Path(__file__).parent
DATA   = BASE / "data"
HACK   = BASE / "hackathon_data"
OUTPUT = BASE / "output"
OUTPUT.mkdir(exist_ok=True)

SIMPLIFY       = 0.00005
SIMPLIFY_NOISE = 0.001
PLACE          = "Kraków, Poland"

# ── HELPERS ───────────────────────────────────────────────────────────────────
def find_file(root, pattern):
    r = list(Path(root).glob(f"**/{pattern}"))
    return r[0] if r else None

def find_dir(root, name):
    for p in Path(root).rglob(name):
        if p.is_dir():
            return p
    return None

def read(path, label, engine=None):
    if path is None or not Path(path).exists():
        print(f"  ✗ {label}: brak pliku")
        return None
    try:
        kw = {"engine": engine} if engine else {}
        gdf = gpd.read_file(path, **kw).to_crs(epsg=4326)
        print(f"  ✓ {label}: {len(gdf)} feat.")
        return gdf
    except Exception as e:
        print(f"  ✗ {label}: {e}")
        return None

def clean_geom(gdf):
    if gdf is None:
        return None
    gdf = gdf.copy()
    active = gdf.geometry.name
    drop = [
        col for col in gdf.columns
        if col != active
        and len(gdf[col].dropna()) > 0
        and isinstance(gdf[col].dropna().iloc[0], BaseGeometry)
    ]
    if drop:
        print(f"    ↳ usuwam extra geom: {drop}")
        gdf = gdf.drop(columns=drop)
    return gdf

def save(gdf, name, keep_cols=None, tol=SIMPLIFY):
    if gdf is None or len(gdf) == 0:
        print(f"  ! Pomijam {name} — brak danych")
        return
    gdf = clean_geom(gdf)
    if gdf is None:
        return
    gdf = gdf.copy()
    if tol > 0:
        gdf["geometry"] = gdf["geometry"].simplify(tol, preserve_topology=True)
    gdf = gdf[gdf["geometry"].notna()]
    if keep_cols:
        cols = [c for c in keep_cols if c in gdf.columns] + [gdf.geometry.name]
        gdf = gdf[cols]
    out = OUTPUT / f"{name}.geojson"
    gdf.to_file(out, driver="GeoJSON")
    kb = out.stat().st_size / 1024
    print(f"  → output/{name}.geojson  ({kb:.0f} KB, {len(gdf)} feat.)")

# ── ULICE z graphml ───────────────────────────────────────────────────────────
print("\n📂 Ulice (osm_streets_krakow.graphml) ...")
graphml = DATA / "osm_streets_krakow.graphml"
if not graphml.exists():
    graphml = DATA / "osm_streets_4000m.graphml"
if graphml.exists():
    try:
        G = ox.load_graphml(graphml)
        streets_gdf = ox.graph_to_gdfs(G, nodes=False)[["geometry","highway","name","length"]]
        streets_gdf = streets_gdf.to_crs(epsg=4326)
        print(f"  ✓ Ulice: {len(streets_gdf)} segmentów")
        save(streets_gdf, "streets", keep_cols=["highway","name","length"])
    except Exception as e:
        print(f"  ✗ graphml błąd: {e}")
else:
    print("  ✗ Brak pliku graphml w data/")


# ── BUDYNKI ───────────────────────────────────────────────────────────────────
print("\n📂 Budynki (data/buildings.geojson) ...")
bld = read(DATA / "buildings.geojson", "Budynki")
if bld is not None:
    bld = bld[bld.geometry.geom_type == "Point"]
    if len(bld) > 8000:
        bld = bld.sample(n=8000, random_state=42)
    print(f"  → Próbka: {len(bld)} punktów")
    save(bld, "buildings", tol=0)

# ── PRZYSTANKI ────────────────────────────────────────────────────────────────
print("\n📂 Przystanki (data/stops.geojson) ...")
stops_raw = read(DATA / "stops.geojson", "Przystanki")
if stops_raw is not None:
    stops = stops_raw.copy()
    def detect_type(row):
        if row.get("railway") == "tram_stop": return "tram"
        if row.get("public_transport") == "stop_position": return "tram"
        return "bus"
    stops["stop_type"] = stops.apply(detect_type, axis=1)
    stops = stops[stops.geometry.geom_type == "Point"]
    print(f"  → Bus: {(stops.stop_type=='bus').sum()}, Tram: {(stops.stop_type=='tram').sum()}")
    save(stops, "stops", keep_cols=["name","stop_type"], tol=0)
else:
    print("  ! Wrzuć stops.geojson z Overpass Turbo do data/")

# ── SMOG ──────────────────────────────────────────────────────────────────────
print("\n📂 Smog (data/smog.geojson) ...")
smog = read(DATA / "smog.geojson", "Smog PM10")
if smog is not None:
    def air_quality(pm10):
        if pm10 < 20: return "dobra"
        if pm10 < 30: return "umiarkowana"
        if pm10 < 40: return "zła"
        return "bardzo zła"
    smog["quality"] = smog["PM10"].apply(air_quality)
    save(smog, "smog", tol=0,
         keep_cols=["Dzielnica","PM10","PM10_szacowane_roczne","quality"])

# ── ŚCIEŻKI ROWEROWE ─────────────────────────────────────────────────────────
print("\n📂 Ścieżki rowerowe ...")
ciagi_dir = find_dir(HACK, "Ciagi_rowerowe")
ciagi = read(
    find_file(ciagi_dir, "*.shp"),
    "Ciagi_rowerowe", engine="pyogrio"
) if ciagi_dir else None

# ── STOJAKI + INFRA ───────────────────────────────────────────────────────────
print("\n📂 Stojaki i infrastruktura ...")
stojaki   = read(find_file(HACK, "Stojaki_ZTP.geojson"),                 "Stojaki ZTP")
infra_ztp = read(find_file(HACK, "Infrastruktura_rowerowa_ZTP.geojson"), "Infra ZTP")

# ── HAŁAS ─────────────────────────────────────────────────────────────────────
print("\n📂 Hałas (0-7) ...")
HALAS_TYPES = {
    0:"drogowy_LDWN",    1:"drogowy_LN",
    2:"kolejowy_LDWN",   3:"kolejowy_LN",
    4:"przemyslowy_LDWN",5:"przemyslowy_LN",
    6:"tramwajowy_LDWN", 7:"tramwajowy_LN",
}
halas_dir    = find_dir(HACK, "halas")
halas_frames = []
if halas_dir:
    for lvl in range(8):
        lvl_dir = halas_dir / str(lvl)
        gj  = find_file(lvl_dir, "*.geojson") if lvl_dir.exists() else None
        gdf = read(gj, f"Hałas {lvl} ({HALAS_TYPES.get(lvl,'')})")
        if gdf is not None:
            gdf["noise_level"] = lvl
            gdf["noise_type"]  = HALAS_TYPES.get(lvl, str(lvl))
            halas_frames.append(gdf[["noise_level","noise_type","geometry"]])
halas = gpd.GeoDataFrame(
    pd.concat(halas_frames, ignore_index=True), crs="EPSG:4326"
) if halas_frames else None
if halas is not None:
    print(f"  → Hałas łącznie: {len(halas)} polygonów")

# ── ZIELEŃ ────────────────────────────────────────────────────────────────────
print("\n📂 Zieleń (PTLZ / PTTR / PTUT) ...")
GREEN_LABELS  = {"PTLZ":"las","PTTR":"trawnik","PTUT":"park"}
zielen_dir    = find_dir(HACK, "Zielen")
zielen_frames = []
if zielen_dir:
    for sub in ["PTLZ","PTTR","PTUT"]:
        sub_dir = zielen_dir / sub
        shp = find_file(sub_dir, "*.shp") if sub_dir.exists() else None
        gdf = read(shp, f"Zieleń {sub}", engine="pyogrio")
        if gdf is not None:
            gdf["green_type"]  = sub
            gdf["green_label"] = GREEN_LABELS.get(sub, sub)
            zielen_frames.append(gdf[["green_type","green_label","geometry"]])
zielen = gpd.GeoDataFrame(
    pd.concat(zielen_frames, ignore_index=True), crs="EPSG:4326"
) if zielen_frames else None
if zielen is not None:
    print(f"  → Zieleń łącznie: {len(zielen)} polygonów")

# ── EKSPORT ───────────────────────────────────────────────────────────────────
print("\n💾 Eksportuję ...")
save(ciagi,    "cycling_paths")
save(stojaki,  "bike_racks")
save(infra_ztp,"bike_infra")
save(halas,    "noise",       keep_cols=["noise_level","noise_type"], tol=SIMPLIFY_NOISE)
save(zielen,   "green_areas", keep_cols=["green_type","green_label"])

print("\n✅ output/:")
total = 0
for f in sorted(OUTPUT.glob("*")):
    kb = f.stat().st_size / 1024
    total += kb
    print(f"   {f.name:<32} {kb:>7.0f} KB")
print(f"   {'ŁĄCZNIE':<32} {total:>7.0f} KB")
print("\n▶  Otwórz index.html przez Live Server")
print("▶  Liczniki: python fetch_counters.py")