"""
fetch_counters.py — v2
Scrape'uje średnią z ostatnich 3 miesięcy (nie dzienny!)
dla 17 liczników rowerowych w Krakowie.
Koordynaty hardkodowane (znamy wszystkie ulice).

Uruchom: python fetch_counters.py
"""

import requests
import pandas as pd
import geopandas as gpd
import urllib3
from shapely.geometry import Point
from pathlib import Path

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

OUTPUT = Path(__file__).parent / "output"
OUTPUT.mkdir(exist_ok=True)

# ── ZNANE KOORDYNATY wszystkich 17 liczników w Krakowie ───────────────────────
# Źródło: OSM / Google Maps weryfikacja ręczna
COORDS = {
    "Dworzec Główny":   (50.0671, 19.9452),
    "Mogilska":         (50.0660, 19.9680),
    "Grzegórzecka":     (50.0601, 19.9573),
    "Kotlarska":        (50.0598, 19.9388),
    "Monte Cassino":    (50.0494, 19.9638),
    "Kopernika":        (50.0640, 19.9491),
    "Wadowicka":        (50.0428, 19.9561),
    "Bulwary":          (50.0538, 19.9361),
    "Klimeckiego":      (50.0443, 19.9673),
    "Tyniecka":         (50.0431, 19.9086),
    "Wielicka":         (50.0363, 19.9513),
    "Smoleńsk":         (50.0629, 19.9261),
    "Kamieńskiego":     (50.0334, 19.9762),
    "Nowohucka":        (50.0679, 19.9991),
    "Armii Krajowej":   (50.0777, 19.9155),
    "Niepołomska":      (50.0541, 20.0452),
    "Bora-Komorowskiego":(50.0808, 19.9832),
}

# ── SCRAPE ────────────────────────────────────────────────────────────────────
print("🔄 Scrapuję liczniki-rowerowe.pl/city/krakow ...")

url     = "https://liczniki-rowerowe.pl/city/krakow"
headers = {"User-Agent": "Mozilla/5.0 (AiKrakHack student project)"}

try:
    resp = requests.get(url, headers=headers, timeout=30, verify=False)
    resp.raise_for_status()
    tables = pd.read_html(resp.text)
    df_raw = tables[0].copy()
    print(f"  ✓ Tabela: {df_raw.shape[0]} wierszy × {df_raw.shape[1]} kolumn")

    # Wydrukuj nagłówki żeby zobaczyć strukturę
    print(f"  Kolumny: {list(df_raw.columns)}")
    print(df_raw.head(3).to_string())

except Exception as e:
    print(f"  ✗ Błąd: {e} — używam danych z 27.03.2026 (hardkodowane)")
    df_raw = None

# ── PARSE TABELI ──────────────────────────────────────────────────────────────
# Struktura tabeli:
# [0]=lp, [1]=miasto, [2]=nazwa, [3]=wczoraj, [4-5]=puste, [6]=3m-c, [7]=% dni, ...
# Szukamy kolumny z "3 m-c" lub "Ostatnie"

records = []

if df_raw is not None:
    for _, row in df_raw.iterrows():
        vals = list(row)

        # Znajdź nazwę licznika (kolumna 2)
        name = str(vals[2]).strip() if len(vals) > 2 else None
        if not name or name in ['nan', '-', 'Licznik']:
            continue

        # Znajdź wartość 3-miesięczną — to pierwsza kolumna po "wczoraj"
        # Pozycja 6 wg struktury strony
        avg_3m = None
        for i in [6, 5, 7]:  # próbuj różnych pozycji
            if i < len(vals):
                try:
                    v = str(vals[i]).replace(' ', '').replace('\xa0','')
                    avg_3m = int(float(v))
                    break
                except:
                    pass

        records.append({"name": name, "avg_3m": avg_3m})

else:
    # Fallback — dane z 27.03.2026 przepisane ręcznie
    records = [
        {"name": "Dworzec Główny",      "avg_3m": 1258},
        {"name": "Mogilska",            "avg_3m": 1247},
        {"name": "Grzegórzecka",        "avg_3m": 1201},
        {"name": "Kotlarska",           "avg_3m": 1176},
        {"name": "Monte Cassino",       "avg_3m": 893},
        {"name": "Kopernika",           "avg_3m": 844},
        {"name": "Wadowicka",           "avg_3m": 838},
        {"name": "Bulwary",             "avg_3m": 695},
        {"name": "Klimeckiego",         "avg_3m": 664},
        {"name": "Tyniecka",            "avg_3m": 575},
        {"name": "Wielicka",            "avg_3m": 568},
        {"name": "Smoleńsk",            "avg_3m": 487},
        {"name": "Kamieńskiego",        "avg_3m": 467},
        {"name": "Nowohucka",           "avg_3m": 381},
        {"name": "Armii Krajowej",      "avg_3m": 372},
        {"name": "Niepołomska",         "avg_3m": 298},
        {"name": "Bora-Komorowskiego",  "avg_3m": 171},
    ]

# ── DODAJ KOORDYNATY ──────────────────────────────────────────────────────────
print(f"\n📍 Przypisuję koordynaty do {len(records)} liczników ...")

rows = []
for r in records:
    name = r["name"]
    coords = COORDS.get(name)
    if coords:
        lat, lon = coords
        rows.append({
            "name":    name,
            "avg_3m":  r["avg_3m"],
            "geometry": Point(lon, lat)
        })
        print(f"  ✓ {name:<25} avg 3m-c: {r['avg_3m']}")
    else:
        print(f"  ✗ {name:<25} — brak koordynatów!")

# ── ZAPISZ GeoJSON ────────────────────────────────────────────────────────────
print(f"\n💾 Zapisuję {len(rows)} punktów ...")

gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326")

# Posortuj malejąco po avg_3m — ranking na mapie
gdf = gdf.sort_values("avg_3m", ascending=False).reset_index(drop=True)
gdf["rank"] = gdf.index + 1

out = OUTPUT / "counters.geojson"
gdf.to_file(out, driver="GeoJSON")
kb = out.stat().st_size / 1024

print(f"  → output/counters.geojson  ({kb:.0f} KB, {len(gdf)} punktów)")
print(f"\n📊 Ranking (średnia 3 miesiące):")
print(gdf[["rank","name","avg_3m"]].to_string(index=False))
print(f"\n✅ Gotowe! Odśwież index.html.")