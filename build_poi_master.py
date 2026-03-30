import pandas as pd
import numpy as np
import os
import geopandas as gpd
from scipy.spatial import cKDTree
from collections import Counter

# Целевые типы бизнеса
TARGET_TYPES = ['cafe', 'hotel', 'hostel', 'recreation', 'souvenir', 'travel_agency', 'attraction']

# ---------- Словари сопоставления ----------
main_type_map = {
    'Ресторан': 'cafe',
    'Кафе': 'cafe',
    'Кофейня': 'cafe',
    'Столовая': 'cafe',
    'Пиццерия': 'cafe',
    'Бар': 'cafe',
    'Караоке-клуб': 'cafe',
    'Паб': 'cafe',
    'Кальянная': 'cafe',
    'Бургерная': 'cafe',
    'Суши-бар': 'cafe',
    'Кулинария': 'cafe',
    'Чайная': 'cafe',
    'Кондитерская': 'cafe',
    'Пончиковая': 'cafe',
    'Блинная': 'cafe',
    'Вареничная': 'cafe',
    'Пельменная': 'cafe',
    'Шашлычная': 'cafe',
    'Хинкальная': 'cafe',
    'Кухня': 'cafe',
    'Доставка еды': 'cafe',
    'Ресторанный дворик': 'cafe',
    'Фуд-корт': 'cafe',
    'Фуд-трак': 'cafe',
    'Кейтеринг': 'cafe',
    'Отель': 'hotel',
    'Гостиница': 'hotel',
    'Гостевой дом': 'hotel',
    'Мини-отель': 'hotel',
    'Апарт-отель': 'hotel',
    'Бутик-отель': 'hotel',
    'Спа-отель': 'hotel',
    'Отель для проживания с животными': 'hotel',
    'Хостел': 'hostel',
    'Турбаза': 'recreation',
    'База отдыха': 'recreation',
    'Кемпинг': 'recreation',
    'Глэмпинг': 'recreation',
    'Парк-отель': 'recreation',
    'Загородный отель': 'recreation',
    'Курортный отель': 'recreation',
    'Санаторий': 'recreation',
    'Профилакторий': 'recreation',
    'Дом отдыха': 'recreation',
    'Баня': 'recreation',
    'Сауна': 'recreation',
    'Бассейн': 'recreation',
    'Аквапарк': 'recreation',
    'Спортивный комплекс': 'recreation',
    'Фитнес-клуб': 'recreation',
    'Спа-центр': 'recreation',
    'Йога-центр': 'recreation',
    'Танцевальная студия': 'recreation',
    'Спортивная школа': 'recreation',
    'Стадион': 'recreation',
    'Ледовый дворец': 'recreation',
    'Каток': 'recreation',
    'Горнолыжный курорт': 'recreation',
    'Пляж': 'recreation',
    'Вейк-парк': 'recreation',
    'Картинг': 'recreation',
    'Пейнтбол': 'recreation',
    'Лазертаг': 'recreation',
    'Тир': 'recreation',
    'Скалодром': 'recreation',
    'Верёвочный парк': 'recreation',
    'Батутный центр': 'recreation',
    'Детская площадка': 'recreation',
    'Парк развлечений': 'recreation',
    'Квест': 'travel_agency',
    'Квест-комната': 'travel_agency',
    'Экскурсионное бюро': 'travel_agency',
    'Туристическое агентство': 'travel_agency',
    'Туроператор': 'travel_agency',
    'Организация мероприятий': 'travel_agency',
    'Тимбилдинг': 'travel_agency',
    'Прокат велосипедов': 'travel_agency',
    'Прокат лодок': 'travel_agency',
    'Прокат снаряжения': 'travel_agency',
    'Пункт проката': 'travel_agency',
    'Магазин подарков': 'souvenir',
    'Сувенирная лавка': 'souvenir',
    'Сувенирный магазин': 'souvenir',
    'Магазин товаров для туризма': 'souvenir',
    'Галерея': 'attraction',
    'Музей': 'attraction',
    'Выставочный центр': 'attraction',
    'Выставка': 'attraction',
    'Театр': 'attraction',
    'Цирк': 'attraction',
    'Концертный зал': 'attraction',
    'Филармония': 'attraction',
    'Дом культуры': 'attraction',
    'Кинотеатр': 'attraction',
    'Памятник': 'attraction',
    'Монумент': 'attraction',
    'Мемориал': 'attraction',
    'Обелиск': 'attraction',
    'Стела': 'attraction',
    'Бюст': 'attraction',
    'Усадьба': 'attraction',
    'Имение': 'attraction',
    'Дворец': 'attraction',
    'Замок': 'attraction',
    'Крепость': 'attraction',
    'Башня': 'attraction',
    'Храм': 'attraction',
    'Церковь': 'attraction',
    'Собор': 'attraction',
    'Монастырь': 'attraction',
    'Часовня': 'attraction',
    'Мечеть': 'attraction',
    'Дацан': 'attraction',
    'Святилище': 'attraction',
    'Водопад': 'attraction',
    'Пещера': 'attraction',
    'Грот': 'attraction',
    'Каньон': 'attraction',
    'Скала': 'attraction',
    'Утёс': 'attraction',
    'Родник': 'attraction',
    'Источник': 'attraction',
    'Озеро': 'attraction',
    'Водохранилище': 'attraction',
    'Плотина': 'attraction',
    'Смотровая площадка': 'attraction',
    'Обзорная площадка': 'attraction',
    'Видовая точка': 'attraction',
    'Заповедник': 'attraction',
    'Национальный парк': 'attraction',
    'Природный парк': 'attraction',
    'Ботанический сад': 'attraction',
    'Зоопарк': 'attraction',
    'Океанариум': 'attraction',
    'Дельфинарий': 'attraction',
    'Аквариум': 'attraction',
    'Планетарий': 'attraction',
    'Обсерватория': 'attraction',
}

agr_type_map = {
    'питание': 'cafe',
    'размещение': 'hotel',
    'культура': 'attraction',
    'развлечения': 'recreation',
    'экскурсии': 'travel_agency',
    'магазины': 'souvenir',
    'другое': None,
}

def safe_float(x):
    try:
        return float(x)
    except:
        return np.nan

def load_main_data():
    """Загружает unshattered_updated_data.csv или main_data.csv."""
    if os.path.exists('files/unshattered_updated_data.csv'):
        df = pd.read_csv('files/unshattered_updated_data.csv')
    elif os.path.exists('files/main_data.csv'):
        df = pd.read_csv('files/main_data.csv')
    else:
        return pd.DataFrame()
    required = ['id', 'name', 'lat', 'lon', 'type', 'rating', 'reviews_number', 'source']
    for col in required:
        if col not in df.columns:
            df[col] = np.nan if col not in ['id', 'name'] else ''
    df['lat'] = df['lat'].apply(safe_float)
    df['lon'] = df['lon'].apply(safe_float)
    df.dropna(subset=['lat', 'lon'], inplace=True)
    df['business_type'] = df['type'].map(main_type_map)
    df = df[df['business_type'].isin(TARGET_TYPES)]
    df['source_detail'] = 'main_data'
    return df[['id', 'name', 'lat', 'lon', 'business_type', 'rating', 'reviews_number', 'source_detail']]

def load_places():
    """Загружает places.csv и определяет тип по названию."""
    if not os.path.exists('files/places.csv'):
        return pd.DataFrame()
    df = pd.read_csv('files/places.csv')
    if 'latitude' not in df.columns or 'longitude' not in df.columns:
        return pd.DataFrame()
    df.rename(columns={'latitude': 'lat', 'longitude': 'lon', 'reviews_count': 'reviews_number'}, inplace=True)
    df['lat'] = df['lat'].apply(safe_float)
    df['lon'] = df['lon'].apply(safe_float)
    df.dropna(subset=['lat', 'lon'], inplace=True)
    def guess_type(name):
        name = str(name).lower()
        if any(x in name for x in ['хостел', 'hostel']):
            return 'hostel'
        if any(x in name for x in ['отель', 'гостиница', 'hotel', 'inn']):
            return 'hotel'
        if any(x in name for x in ['кафе', 'ресторан', 'кофейня', 'cafe', 'coffee', 'бар', 'бар']):
            return 'cafe'
        if any(x in name for x in ['база отдыха', 'турбаза', 'кемпинг', 'recreation', 'camp']):
            return 'recreation'
        if any(x in name for x in ['сувенир', 'подарк', 'souvenir']):
            return 'souvenir'
        if any(x in name for x in ['турагентство', 'экскурс', 'travel']):
            return 'travel_agency'
        if any(x in name for x in ['музей', 'памятник', 'галерея', 'достопримечательность', 'attraction']):
            return 'attraction'
        return None
    df['business_type'] = df['name'].apply(guess_type)
    df = df[df['business_type'].isin(TARGET_TYPES)]
    df['source_detail'] = 'places'
    if 'id' not in df.columns:
        df['id'] = range(len(df))
    return df[['id', 'name', 'lat', 'lon', 'business_type', 'rating', 'reviews_number', 'source_detail']]

def load_data_tourism():
    """Загружает data_tourism.geojson."""
    if not os.path.exists('files/data_tourism.geojson'):
        return pd.DataFrame()
    gdf = gpd.read_file('files/data_tourism.geojson')
    df = pd.DataFrame(gdf.drop(columns='geometry'))
    if 'lat' not in df.columns and 'lon' not in df.columns:
        df['lon'] = gdf.geometry.x
        df['lat'] = gdf.geometry.y
    df['lat'] = df['lat'].apply(safe_float)
    df['lon'] = df['lon'].apply(safe_float)
    df.dropna(subset=['lat', 'lon'], inplace=True)
    if 'agr_type' in df.columns:
        df['business_type'] = df['agr_type'].map(agr_type_map)
    else:
        df['business_type'] = None
    df = df[df['business_type'].isin(TARGET_TYPES)]
    if 'id' not in df.columns:
        df['id'] = range(len(df))
    if 'name' not in df.columns:
        df['name'] = ''
    if 'rating' not in df.columns:
        df['rating'] = 0
    if 'reviews_number' not in df.columns:
        df['reviews_number'] = 0
    df['source_detail'] = 'data_tourism'
    return df[['id', 'name', 'lat', 'lon', 'business_type', 'rating', 'reviews_number', 'source_detail']]

def load_af_all():
    """Загружает af_all_2024.csv и классифицирует как hotel."""
    if not os.path.exists('files/af_all_2024.csv'):
        return pd.DataFrame()
    df = pd.read_csv('files/af_all_2024.csv')
    if 'lat' not in df.columns or 'lon' not in df.columns:
        return pd.DataFrame()
    df['lat'] = df['lat'].apply(safe_float)
    df['lon'] = df['lon'].apply(safe_float)
    df.dropna(subset=['lat', 'lon'], inplace=True)
    df['business_type'] = 'hotel'
    df['source_detail'] = 'af_all_2024'
    if 'id' not in df.columns:
        df['id'] = df.index
    if 'name' not in df.columns:
        df['name'] = df.get('full_name', '')
    if 'rating' not in df.columns:
        df['rating'] = 0
    if 'reviews_number' not in df.columns:
        df['reviews_number'] = df.get('number_reviews', 0)
    return df[['id', 'name', 'lat', 'lon', 'business_type', 'rating', 'reviews_number', 'source_detail']]

def load_part_passport():
    """Загружает part_passport.csv."""
    if not os.path.exists('files/part_passport.csv'):
        return pd.DataFrame()
    df = pd.read_csv('files/part_passport.csv')
    if 'lat' not in df.columns or 'lon' not in df.columns:
        return pd.DataFrame()
    df['lat'] = df['lat'].apply(safe_float)
    df['lon'] = df['lon'].apply(safe_float)
    df.dropna(subset=['lat', 'lon'], inplace=True)
    def get_type(row):
        name = str(row.get('name', '')).lower()
        if 'гостевой дом' in name or 'гостиница' in name or 'отель' in name:
            return 'hotel'
        if 'база отдыха' in name or 'турбаза' in name or 'кемпинг' in name:
            return 'recreation'
        vid = str(row.get('Вид коллективного средства размещения (хостел, гостиница, санаторий, квартиры гост.типа)', '')).lower()
        if 'гостиница' in vid or 'отель' in vid:
            return 'hotel'
        if 'хостел' in vid:
            return 'hostel'
        if 'санаторий' in vid or 'база отдыха' in vid:
            return 'recreation'
        return None
    df['business_type'] = df.apply(get_type, axis=1)
    df = df[df['business_type'].isin(TARGET_TYPES)]
    df['source_detail'] = 'part_passport'
    if 'id' not in df.columns:
        df['id'] = df.index
    if 'name' not in df.columns:
        df['name'] = df.get('Наименование коллективного средства размещения', '')
    if 'rating' not in df.columns:
        df['rating'] = 0
    if 'reviews_number' not in df.columns:
        df['reviews_number'] = 0
    return df[['id', 'name', 'lat', 'lon', 'business_type', 'rating', 'reviews_number', 'source_detail']]

def load_part_ostrovok():
    """Загружает part_ostrovok.csv."""
    if not os.path.exists('files/part_ostrovok.csv'):
        return pd.DataFrame()
    df = pd.read_csv('files/part_ostrovok.csv')
    if 'lat' not in df.columns or 'lon' not in df.columns:
        return pd.DataFrame()
    df['lat'] = df['lat'].apply(safe_float)
    df['lon'] = df['lon'].apply(safe_float)
    df.dropna(subset=['lat', 'lon'], inplace=True)
    df['business_type'] = 'hotel'
    df.loc[df['name'].str.lower().str.contains('хостел', na=False), 'business_type'] = 'hostel'
    df['source_detail'] = 'part_ostrovok'
    if 'id' not in df.columns:
        df['id'] = df.index
    if 'name' not in df.columns:
        df['name'] = df.get('name', '')
    if 'rating' not in df.columns:
        df['rating'] = df.get('rating.total', 0)
    if 'reviews_number' not in df.columns:
        df['reviews_number'] = 0
    return df[['id', 'name', 'lat', 'lon', 'business_type', 'rating', 'reviews_number', 'source_detail']]

def load_sights():
    """Загружает Irk_obl_sights.csv и классифицирует как attraction."""
    file_path = 'files/Irk_obl_sights.csv'
    if not os.path.exists(file_path):
        print(f"Файл {file_path} не найден, пропускаем.")
        return pd.DataFrame()
    
    # Пробуем разные кодировки
    encodings = ['utf-8', 'utf-16', 'latin1', 'cp1251', 'utf-8-sig']
    df = None
    for enc in encodings:
        try:
            df = pd.read_csv(file_path, sep='\t', encoding=enc, on_bad_lines='skip')
            print(f"Файл {file_path} успешно прочитан в кодировке {enc}")
            break
        except UnicodeDecodeError:
            continue
        except Exception as e:
            print(f"Ошибка при чтении файла {file_path} с кодировкой {enc}: {e}")
            continue
    
    if df is None:
        # Последняя попытка: читать как бинарный и заменить ошибки
        df = pd.read_csv(file_path, sep='\t', encoding='utf-8', errors='replace')
        print("Файл прочитан с заменой некорректных символов.")
    
    # Если df всё ещё None, вернуть пустой DataFrame
    if df is None:
        print("Не удалось прочитать файл.")
        return pd.DataFrame()
    
    # Убедимся, что колонки с координатами есть
    if 'lat' not in df.columns or 'lon' not in df.columns:
        # Попробуем переименовать, если колонки называются иначе
        possible_lat = ['lat', 'latitude', 'Lat', 'LAT', 'широта']
        possible_lon = ['lon', 'longitude', 'Lon', 'LON', 'долгота']
        for col in possible_lat:
            if col in df.columns:
                df.rename(columns={col: 'lat'}, inplace=True)
                break
        for col in possible_lon:
            if col in df.columns:
                df.rename(columns={col: 'lon'}, inplace=True)
                break
    
    if 'lat' not in df.columns or 'lon' not in df.columns:
        print("В файле отсутствуют колонки с координатами (lat/lon).")
        return pd.DataFrame()
    
    # Преобразуем координаты (запятые на точки)
    df['lat'] = df['lat'].astype(str).str.replace(',', '.').apply(safe_float)
    df['lon'] = df['lon'].astype(str).str.replace(',', '.').apply(safe_float)
    df.dropna(subset=['lat', 'lon'], inplace=True)
    
    # Если есть колонка agr_type, используем её для определения типа, иначе все достопримечательности
    if 'agr_type' in df.columns:
        df['business_type'] = df['agr_type'].map(agr_type_map)
        df['business_type'] = df['business_type'].fillna('attraction')
    else:
        df['business_type'] = 'attraction'
    
    df['source_detail'] = 'sights'
    
    if 'id' not in df.columns:
        df['id'] = range(len(df))
    if 'name' not in df.columns:
        df['name'] = ''
    if 'rating' not in df.columns:
        df['rating'] = 0
    if 'reviews_number' not in df.columns:
        df['reviews_number'] = 0
    
    return df[['id', 'name', 'lat', 'lon', 'business_type', 'rating', 'reviews_number', 'source_detail']]

def main():
    print("Загрузка данных из различных источников...")
    dfs = []
    dfs.append(load_main_data())
    dfs.append(load_places())
    dfs.append(load_data_tourism())
    dfs.append(load_af_all())
    dfs.append(load_part_passport())
    dfs.append(load_part_ostrovok())
    dfs.append(load_sights())

    poi = pd.concat(dfs, ignore_index=True, sort=False)
    # Удаляем дубликаты по координатам
    poi = poi.drop_duplicates(subset=['lat', 'lon'], keep='first')
    # Сбрасываем индексы
    poi = poi.reset_index(drop=True)
    # Удаляем строки с отсутствующим типом
    poi = poi[poi['business_type'].isin(TARGET_TYPES)]
    print(f"Всего собрано {len(poi)} объектов POI с типами.")
    
    # Сохраняем промежуточный файл без признаков
    os.makedirs('files', exist_ok=True)
    poi.to_csv('files/poi_master.csv', index=False)
    print("Сохранено в files/poi_master.csv")

    # Расчёт пространственных признаков (плотность других типов в радиусе 500 м)
    print("Расчёт пространственных признаков для POI (плотность других типов в радиусе 500 м)...")
    coords_rad = np.radians(poi[['lat', 'lon']].values)
    tree = cKDTree(coords_rad)
    r_rad = 0.0045  # ~500 м

    poi_type_list = poi['business_type'].tolist()

    poi_cafe = []
    poi_hotel = []
    poi_hostel = []
    poi_recreation = []
    poi_souvenir = []
    poi_travel = []
    poi_attraction = []

    for idx in range(len(poi)):
        indices = tree.query_ball_point(coords_rad[idx], r=r_rad)
        # исключаем саму точку
        types = [poi_type_list[i] for i in indices if i != idx]
        cnt = Counter(types)
        poi_cafe.append(cnt.get('cafe', 0))
        poi_hotel.append(cnt.get('hotel', 0))
        poi_hostel.append(cnt.get('hostel', 0))
        poi_recreation.append(cnt.get('recreation', 0))
        poi_souvenir.append(cnt.get('souvenir', 0))
        poi_travel.append(cnt.get('travel_agency', 0))
        poi_attraction.append(cnt.get('attraction', 0))

    poi['poi_cafe'] = poi_cafe
    poi['poi_hotel'] = poi_hotel
    poi['poi_hostel'] = poi_hostel
    poi['poi_recreation'] = poi_recreation
    poi['poi_souvenir'] = poi_souvenir
    poi['poi_travel_agency'] = poi_travel
    poi['poi_attraction'] = poi_attraction

    # Сохраняем POI с признаками
    poi.to_csv('files/poi_with_features.csv', index=False)
    print("POI с признаками сохранены в files/poi_with_features.csv")

    # Расчёт средних профилей по типам (уже не используется, но оставим для совместимости)
    print("Расчёт профилей типов бизнеса...")
    profile_cols = ['poi_cafe', 'poi_hotel', 'poi_hostel', 'poi_recreation',
                    'poi_souvenir', 'poi_travel_agency', 'poi_attraction']
    profiles = poi.groupby('business_type')[profile_cols].mean()
    profiles.to_csv('files/business_profiles.csv')
    print("Профили сохранены в files/business_profiles.csv")

if __name__ == '__main__':
    main()