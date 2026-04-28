"""
fetch_districts.py
Pobiera granice 18 dzielnic Krakowa z OpenStreetMap.
"""
import osmnx as ox
import geopandas as gpd
from pathlib import Path

OUTPUT = Path(__file__).parent / "output"
OUTPUT.mkdir(exist_ok=True)

print("Pobieram granice dzielnic Krakowa z OSM...")

# admin_level=9 to w polskim podziale OSM dzielnice miast (np. Dzielnica I Stare Miasto)
districts = ox.features_from_place("Kraków, Poland", tags={"admin_level": "9"})

# Zostawiamy tylko obszary (poligony), ignorujemy punkty orientacyjne
districts = districts[districts.geometry.type.isin(['Polygon', 'MultiPolygon'])]

# Filtrujemy kolumny - potrzebujemy tylko nazwy i geometrii
districts = districts[['name', 'geometry']]

out_file = OUTPUT / "districts.geojson"
districts.to_file(out_file, driver="GeoJSON")

print(f"✅ Gotowe! Zapisano {len(districts)} dzielnic do {out_file.name}")