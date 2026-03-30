"""
Скрипт для расчёта пространственных признаков для объектов недвижимости (таблица offers).
Для каждого объекта вычисляются:
- количество POI каждого типа в радиусе 500 м (poi_cafe, poi_hotel, ...)
- расстояние до ближайшей федеральной дороги (nearest_road_dist)
- расстояние до ближайшей реки (nearest_river_dist)
- расстояние до центра ближайшего населённого пункта (nearest_locality_dist)
Результат сохраняется в таблицу offers_features (или CSV).
"""
import pandas as pd
import numpy as np
import geopandas as gpd
from sqlalchemy import text
from scipy.spatial import cKDTree
from pyproj import Transformer
import os
from collections import Counter
from db import engine

# Константы
BUFFER_RADIUS_M = 500          # радиус поиска POI в метрах
BUFFER_RADIUS_DEG = 0.0045     # приблизительно 500 м в градусах
LOCALITIES_PATH = 'files/localities_Irk_obl.geojson'
ROADS_PATH = 'files/roads 32648.geojson'
RIVERS_PATH = 'files/rivers.geojson'
POI_PATH = 'files/poi_with_features.csv'
OUTPUT_TABLE = 'offers_features'

def load_offers():
    """Загружает объекты недвижимости из БД."""
    query = "SELECT id, lat, lng FROM offers WHERE lat IS NOT NULL AND lng IS NOT NULL"
    df = pd.read_sql(query, engine)
    df.rename(columns={'lng': 'lon'}, inplace=True)
    return df

def load_poi():
    """Загружает POI с координатами и типами."""
    if not os.path.exists(POI_PATH):
        raise FileNotFoundError("Сначала запустите build_poi_master.py")
    df = pd.read_csv(POI_PATH)
    # Убеждаемся, что есть нужные колонки
    needed = ['lat', 'lon', 'business_type']
    for col in needed:
        if col not in df.columns:
            raise ValueError(f"В файле POI отсутствует колонка {col}")
    return df[needed]

def load_road_points():
    if not os.path.exists(ROADS_PATH):
        return None
    gdf = gpd.read_file(ROADS_PATH)
    # Проектируем в метрическую систему (EPSG:32648)
    gdf = gdf.to_crs('EPSG:32648')
    points = []
    for geom in gdf.geometry:
        if geom.geom_type == 'MultiLineString':
            for line in geom.geoms:
                points.extend(list(line.coords))
        elif geom.geom_type == 'LineString':
            points.extend(list(geom.coords))
    if points:
        return np.array(points)
    return None

def load_river_points():
    if not os.path.exists(RIVERS_PATH):
        return None
    gdf = gpd.read_file(RIVERS_PATH)
    gdf = gdf.to_crs('EPSG:32648')
    points = []
    for geom in gdf.geometry:
        if geom.geom_type == 'MultiLineString':
            for line in geom.geoms:
                points.extend(list(line.coords))
        elif geom.geom_type == 'LineString':
            points.extend(list(geom.coords))
    if points:
        return np.array(points)
    return None

def load_localities_centroids():
    if not os.path.exists(LOCALITIES_PATH):
        return None
    gdf = gpd.read_file(LOCALITIES_PATH)
    gdf = gdf.to_crs('EPSG:32648')
    gdf['centroid'] = gdf.geometry.centroid
    centroids = gdf['centroid'].apply(lambda p: (p.x, p.y)).tolist()
    return np.array(centroids)

def main():
    print("Загрузка объектов недвижимости...")
    offers = load_offers()
    print(f"Загружено {len(offers)} объектов.")

    print("Загрузка POI...")
    poi = load_poi()
    print(f"Загружено {len(poi)} точек POI.")

    print("Построение деревьев для быстрого поиска...")
    # Для POI строим дерево в радианах (для поиска по радиусу в градусах)
    poi_coords_rad = np.radians(poi[['lat', 'lon']].values)
    poi_tree = cKDTree(poi_coords_rad)

    # Для расстояний до дорог, рек и населённых пунктов нужна метрическая проекция
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32648", always_xy=True)

    road_points = load_road_points()
    if road_points is not None:
        road_tree = cKDTree(road_points)
        print(f"Загружено {len(road_points)} точек дорог.")
    else:
        road_tree = None
        print("Данные дорог не загружены.")

    river_points = load_river_points()
    if river_points is not None:
        river_tree = cKDTree(river_points)
        print(f"Загружено {len(river_points)} точек рек.")
    else:
        river_tree = None
        print("Данные рек не загружены.")

    loc_centroids = load_localities_centroids()
    if loc_centroids is not None:
        loc_tree = cKDTree(loc_centroids)
        print(f"Загружено {len(loc_centroids)} центроидов населённых пунктов.")
    else:
        loc_tree = None
        print("Данные населённых пунктов не загружены.")

    print("Расчёт признаков для каждого объекта...")
    results = []
    r_rad = BUFFER_RADIUS_DEG

    for idx, row in offers.iterrows():
        # Поиск POI в радиусе
        indices = poi_tree.query_ball_point(np.radians([row['lat'], row['lon']]), r=r_rad)
        types = poi.iloc[indices]['business_type'].tolist() if len(indices) > 0 else []
        counter = Counter(types)

        # Преобразование координат в метрическую систему для расстояний
        x, y = transformer.transform(row['lon'], row['lat'])

        dist_road = -1
        if road_tree is not None:
            dist_road, _ = road_tree.query([[x, y]], k=1)
            dist_road = dist_road[0] / 1000  # в км

        dist_river = -1
        if river_tree is not None:
            dist_river, _ = river_tree.query([[x, y]], k=1)
            dist_river = dist_river[0] / 1000

        dist_loc = -1
        if loc_tree is not None:
            dist_loc, _ = loc_tree.query([[x, y]], k=1)
            dist_loc = dist_loc[0] / 1000

        results.append({
            'id': row['id'],
            'poi_cafe': counter.get('cafe', 0),
            'poi_hotel': counter.get('hotel', 0),
            'poi_hostel': counter.get('hostel', 0),
            'poi_recreation': counter.get('recreation', 0),
            'poi_souvenir': counter.get('souvenir', 0),
            'poi_travel_agency': counter.get('travel_agency', 0),
            'poi_attraction': counter.get('attraction', 0),
            'nearest_road_dist': dist_road,
            'nearest_river_dist': dist_river,
            'nearest_locality_dist': dist_loc,
            'lat': row['lat'],
            'lon': row['lon']
        })

    features_df = pd.DataFrame(results)
    print(f"Рассчитано признаков для {len(features_df)} объектов.")

    # Сохраняем в БД и CSV
    features_df.to_sql(OUTPUT_TABLE, engine, if_exists='replace', index=False)
    print(f"Данные сохранены в таблицу {OUTPUT_TABLE}")

    features_df.to_csv('files/offers_features.csv', index=False)
    print("CSV-копия сохранена в files/offers_features.csv")

if __name__ == '__main__':
    main()