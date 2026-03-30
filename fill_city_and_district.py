import time
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter
from sqlalchemy import text
from db import engine

geolocator = Nominatim(user_agent="realty_analyzer_irkutsk", timeout=10)
geocode = RateLimiter(geolocator.reverse, min_delay_seconds=1.1)

def load_municipal_districts():
    """Загружает муниципальные районы из файла MO_Irk_region_4326.geojson."""
    try:
        gdf = gpd.read_file('files/MO_Irk_region_4326.geojson')
        # Используем поле name как название муниципального района
        if 'name' in gdf.columns:
            gdf['municipal_name'] = gdf['name']
        elif 'name_MO' in gdf.columns:
            gdf['municipal_name'] = gdf['name_MO']
        else:
            # Если нет подходящего поля, используем индекс
            gdf['municipal_name'] = gdf.index.astype(str)
        # Оставляем только нужные колонки
        gdf = gdf[['geometry', 'municipal_name']]
        return gdf
    except Exception as e:
        print(f"Ошибка загрузки муниципальных районов: {e}")
        return None

def extract_city_and_district(location):
    if location is None:
        return None, None
    address = location.raw.get('address', {})
    city = None
    for key in ['city', 'town', 'village', 'hamlet']:
        if key in address:
            city = address[key]
            break
    district = None
    for key in ['suburb', 'city_district', 'borough', 'county']:
        if key in address:
            district = address[key]
            break
    return city, district

def add_city_column():
    with engine.connect() as conn:
        result = conn.execute(text("""
            SELECT column_name 
            FROM information_schema.columns 
            WHERE table_name='offers' AND column_name='city'
        """)).fetchone()
        if not result:
            conn.execute(text("ALTER TABLE offers ADD COLUMN city TEXT"))
            conn.commit()
            print("Колонка city добавлена.")
        else:
            print("Колонка city уже существует.")

def add_district_column():
    with engine.connect() as conn:
        result = conn.execute(text("""
            SELECT column_name 
            FROM information_schema.columns 
            WHERE table_name='offers' AND column_name='district'
        """)).fetchone()
        if not result:
            conn.execute(text("ALTER TABLE offers ADD COLUMN district TEXT"))
            conn.commit()
            print("Колонка district добавлена.")
        else:
            print("Колонка district уже существует.")

def add_municipal_district_column():
    with engine.connect() as conn:
        result = conn.execute(text("""
            SELECT column_name 
            FROM information_schema.columns 
            WHERE table_name='offers' AND column_name='municipal_district'
        """)).fetchone()
        if not result:
            conn.execute(text("ALTER TABLE offers ADD COLUMN municipal_district TEXT"))
            conn.commit()
            print("Колонка municipal_district добавлена.")
        else:
            print("Колонка municipal_district уже существует.")

def get_municipal_district(lat, lng, gdf_municipal):
    """Определяет муниципальный район по координатам."""
    if gdf_municipal is None or lat is None or lng is None:
        return None
    point = Point(lng, lat)
    # Ищем полигон, содержащий точку
    mask = gdf_municipal.geometry.contains(point)
    if mask.any():
        return gdf_municipal.loc[mask, 'municipal_name'].iloc[0]
    return None

def main():
    # Добавляем колонки, если их нет
    add_city_column()
    add_district_column()
    add_municipal_district_column()

    # Загружаем муниципальные районы
    gdf_municipal = load_municipal_districts()
    if gdf_municipal is None:
        print("Не удалось загрузить муниципальные районы. Продолжаем без них.")
    else:
        print(f"Загружено {len(gdf_municipal)} муниципальных районов.")

    print("Подключаемся к БД...")
    with engine.connect() as conn:
        # Выбираем записи, у которых нет города, района или муниципального района
        query = text("""
            SELECT id, lat, lng, city, district, municipal_district FROM offers 
            WHERE lat IS NOT NULL AND lng IS NOT NULL
            AND (city IS NULL OR city = '' OR district IS NULL OR district = '' OR municipal_district IS NULL OR municipal_district = '')
        """)
        rows = conn.execute(query).fetchall()
        total = len(rows)
        print(f"Найдено записей для обработки: {total}")

        if total == 0:
            print("Все записи уже имеют необходимые данные.")
            return

        updated_city = 0
        updated_district = 0
        updated_municipal = 0
        for i, row in enumerate(rows, 1):
            obj_id, lat, lng, city, district, municipal = row
            updates = {}

            # Определяем город и район через геокодер, только если они отсутствуют
            if not city or city == '' or not district or district == '':
                try:
                    print(f"Обрабатываем {i}/{total}: ID {obj_id} (геокодирование)")
                    location = geocode((lat, lng), language='ru')
                    if location:
                        new_city, new_district = extract_city_and_district(location)
                        if new_city and (not city or city == ''):
                            updates['city'] = new_city
                            updated_city += 1
                        if new_district and (not district or district == ''):
                            updates['district'] = new_district
                            updated_district += 1
                        print(f"  -> геокодирование: город: {new_city}, район: {new_district}")
                    else:
                        print(f"  -> геокодер не вернул адрес")
                except Exception as e:
                    print(f"  -> ошибка геокодирования: {e}")

            # Определяем муниципальный район, если он отсутствует
            if gdf_municipal is not None and (not municipal or municipal == ''):
                try:
                    muni = get_municipal_district(lat, lng, gdf_municipal)
                    if muni:
                        updates['municipal_district'] = muni
                        updated_municipal += 1
                        print(f"  -> муниципальный район: {muni}")
                except Exception as e:
                    print(f"  -> ошибка определения муниципального района: {e}")

            if updates:
                with engine.begin() as conn2:
                    set_clause = ", ".join([f"{k} = :{k}" for k in updates.keys()])
                    update_query = text(f"UPDATE offers SET {set_clause} WHERE id = :id")
                    updates['id'] = obj_id
                    conn2.execute(update_query, updates)

        print(f"\n✅ Обновлено городов: {updated_city}, районов: {updated_district}, муниципальных районов: {updated_municipal}")

if __name__ == "__main__":
    main()