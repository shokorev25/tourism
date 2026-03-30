import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
from sqlalchemy import text
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import xgboost as xgb
import folium
from streamlit_folium import folium_static, st_folium
from folium.plugins import MarkerCluster, HeatMap
import warnings
import pickle
from scipy.spatial import cKDTree
from pyproj import Transformer
import sys
from collections import Counter
warnings.filterwarnings('ignore')

from db import engine

st.set_page_config(
    page_title="Аналитика туристической недвижимости",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp { background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%); }
    h1, h2, h3 { color: #1e3c72; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
    .metric-label { font-size: 0.9rem; color: #666; margin-bottom: 5px; }
    .metric-value { font-size: 1.8rem; font-weight: bold; color: #1e3c72; }
    .sidebar-header { color: #ecf0f1; font-size: 1.2rem; font-weight: bold; margin-bottom: 20px; }
    .stButton>button {
        background-color: #1e3c72;
        color: white;
        border-radius: 5px;
        border: none;
        padding: 10px 20px;
        font-weight: bold;
    }
    .stButton>button:hover { background-color: #2c5a8c; }
    .dataframe {
        border-collapse: collapse;
        width: 100%;
        border-radius: 10px;
        overflow: hidden;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .dataframe th { background-color: #1e3c72; color: white; padding: 10px; }
    .dataframe td { padding: 8px; border-bottom: 1px solid #ddd; }
    hr { border: 1px solid #1e3c72; opacity: 0.2; }
    .footer { text-align: center; color: #666; font-size: 0.8rem; margin-top: 50px; }
    .info-box {
        background-color: #e8f0fe;
        padding: 15px;
        border-radius: 10px;
        margin-bottom: 20px;
        border-left: 5px solid #1e3c72;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 style='text-align: center;'>Система анализа недвижимости для туристического бизнеса</h1>", unsafe_allow_html=True)
st.markdown("---")

# Инициализация фильтров
if 'filters' not in st.session_state:
    st.session_state.filters = {
        'mode': 'buy',
        'price_min': None,
        'price_max': None,
        'area_min': None,
        'area_max': None,
        'ppm_min': None,
        'ppm_max': None,
        'city': 'Все',
        'district': 'Все',
        'date_range': None
    }

if 'selected_offer_id' not in st.session_state:
    st.session_state.selected_offer_id = None
if 'compare_offer_ids' not in st.session_state:
    st.session_state.compare_offer_ids = []
if 'similar_base_id' not in st.session_state:
    st.session_state.similar_base_id = None

# Загрузка данных из БД
@st.cache_data(ttl=600, show_spinner="Загрузка данных из БД...")
def load_data():
    query = "SELECT * FROM offers WHERE lat IS NOT NULL AND lng IS NOT NULL"
    df = pd.read_sql(query, engine)
    if not df.empty and "created_at" in df.columns:
        df["created_at"] = pd.to_datetime(df["created_at"])
        df["date"] = df["created_at"].dt.date
        df["month"] = df["created_at"].dt.to_period("M").astype(str)
    return df

@st.cache_resource
def load_business_profiles():
    try:
        profiles = pd.read_csv('files/business_profiles.csv', index_col=0)
        return profiles
    except Exception as e:
        st.warning(f"Не удалось загрузить профили бизнеса: {e}")
        return None

@st.cache_data
def load_poi_data():
    try:
        poi = pd.read_csv('files/poi_with_features.csv')
        return poi
    except Exception as e:
        st.warning(f"Не удалось загрузить POI: {e}")
        return pd.DataFrame()

@st.cache_data
def load_offers_features():
    try:
        features = pd.read_csv('files/offers_features.csv')
        return features
    except:
        return pd.DataFrame()

@st.cache_data
def load_localities():
    try:
        import geopandas as gpd
        gdf = gpd.read_file('files/localities_Irk_obl.geojson')
        gdf['centroid'] = gdf.geometry.centroid
        centroids = gdf['centroid'].apply(lambda p: (p.y, p.x)).tolist()
        return np.array(centroids)
    except:
        return np.array([])

@st.cache_data
def load_road_points():
    try:
        import geopandas as gpd
        gdf = gpd.read_file('files/roads 32648.geojson')
        points = []
        for geom in gdf.geometry:
            if geom.geom_type == 'MultiLineString':
                for line in geom.geoms:
                    points.extend(list(line.coords))
            elif geom.geom_type == 'LineString':
                points.extend(list(geom.coords))
        return np.array(points) if points else None
    except:
        return None

@st.cache_data
def load_river_points():
    try:
        import geopandas as gpd
        gdf = gpd.read_file('files/rivers.geojson')
        gdf = gdf.to_crs('EPSG:32648')
        points = []
        for geom in gdf.geometry:
            if geom.geom_type == 'MultiLineString':
                for line in geom.geoms:
                    points.extend(list(line.coords))
            elif geom.geom_type == 'LineString':
                points.extend(list(geom.coords))
        return np.array(points) if points else None
    except:
        return None

df = load_data()

coord_rename = {
    'latitude': 'lat', 'Lat': 'lat', 'LAT': 'lat', 'широта': 'lat',
    'longitude': 'lng', 'lon': 'lng', 'Lon': 'lng', 'LON': 'lng', 'долгота': 'lng'
}
df.rename(columns=coord_rename, inplace=True)

if 'lat' not in df.columns or 'lng' not in df.columns:
    st.error("В загруженных данных отсутствуют координаты (lat/lng). Доступные колонки: " + ", ".join(df.columns.tolist()))
    st.stop()

business_profiles = load_business_profiles()
poi_df = load_poi_data()
offers_features = load_offers_features()
localities_centroids = load_localities()
road_points = load_road_points()
river_points = load_river_points()

AREA_RULES = {
    'cafe': (20, 300),
    'hotel': (300, 10000),
    'hostel': (100, 1000),
    'recreation': (500, 50000),
    'souvenir': (10, 100),
    'travel_agency': (10, 150),
    'attraction': (0, 100000)
}

ml_available = (business_profiles is not None and not poi_df.empty and len(localities_centroids) > 0)

if ml_available:
    poi_coords = poi_df[['lat', 'lon']].values
    poi_tree = cKDTree(np.radians(poi_coords))
    loc_tree = cKDTree(np.radians(localities_centroids))
    if road_points is not None:
        road_tree = cKDTree(road_points)
    else:
        road_tree = None
    if river_points is not None:
        river_tree = cKDTree(river_points)
    else:
        river_tree = None
else:
    st.sidebar.warning("Не загружены профили бизнеса или POI. Некоторые функции будут работать в упрощённом режиме.")

if df.empty:
    st.error("Данные отсутствуют. Пожалуйста, обратитесь к администратору для обновления базы данных.")
    st.stop()

# Функция расчёта признаков на лету
@st.cache_data(ttl=3600, show_spinner="Расчёт пространственных признаков...")
def compute_features_for_df(df, buffer_km, _poi_df, _poi_tree, _loc_tree, _road_tree, _river_tree):
    r_rad = buffer_km * 0.009
    total_list = []
    cafe_list = []
    hotel_list = []
    hostel_list = []
    recreation_list = []
    souvenir_list = []
    travel_list = []
    attraction_list = []
    dist_list = []
    road_dist_list = []
    river_dist_list = []

    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32648", always_xy=True)

    for _, row in df.iterrows():
        indices = _poi_tree.query_ball_point(np.radians([row['lat'], row['lng']]), r=r_rad)
        types = _poi_df.iloc[indices]['business_type'].tolist() if len(indices) > 0 else []
        counter = Counter(types)
        total_list.append(len(indices))
        cafe_list.append(counter.get('cafe', 0))
        hotel_list.append(counter.get('hotel', 0))
        hostel_list.append(counter.get('hostel', 0))
        recreation_list.append(counter.get('recreation', 0))
        souvenir_list.append(counter.get('souvenir', 0))
        travel_list.append(counter.get('travel_agency', 0))
        attraction_list.append(counter.get('attraction', 0))

        dist_loc, _ = _loc_tree.query(np.radians([row['lat'], row['lng']]), k=1)
        dist_list.append(dist_loc * 6371)

        x, y = transformer.transform(row['lng'], row['lat'])
        if _road_tree is not None:
            dist_road, _ = _road_tree.query([[x, y]], k=1)
            road_dist_list.append(dist_road[0] / 1000)
        else:
            road_dist_list.append(-1)
        if _river_tree is not None:
            dist_river, _ = _river_tree.query([[x, y]], k=1)
            river_dist_list.append(dist_river[0] / 1000)
        else:
            river_dist_list.append(-1)

    return (total_list, cafe_list, hotel_list, hostel_list, recreation_list,
            souvenir_list, travel_list, attraction_list,
            dist_list, road_dist_list, river_dist_list)

# Функция создания базовой карты
def create_base_map(center_lat, center_lon, zoom=12):
    return folium.Map(location=[center_lat, center_lon], zoom_start=zoom, tiles='CartoDB positron')

# Функция добавления маркеров объектов недвижимости (без ID)
def add_property_markers(map_obj, df, cluster=True, popup_fields=None, color='blue', icon='info-sign'):
    if popup_fields is None:
        popup_fields = ['address', 'price', 'area']
    marker_cluster = MarkerCluster(name="Объекты недвижимости").add_to(map_obj) if cluster else map_obj
    for _, row in df.iterrows():
        popup_text = ""
        for field in popup_fields:
            if field == 'address':
                popup_text += f"<b>Адрес:</b> {row.get('address', 'н/д')}<br>"
            elif field == 'price':
                popup_text += f"<b>Цена:</b> {row['price']:,.0f} ₽<br>"
            elif field == 'area':
                popup_text += f"<b>Площадь:</b> {row['area']:.1f} м²<br>"
            elif field == 'price_per_m2':
                if pd.notna(row['price_per_m2']):
                    popup_text += f"<b>Цена за м²:</b> {row['price_per_m2']:,.0f} ₽<br>"
                else:
                    popup_text += f"<b>Цена за м²:</b> —<br>"
            elif field == 'description':
                desc = str(row.get('description', ''))[:100] + ('…' if len(str(row.get('description', ''))) > 100 else '')
                popup_text += f"<b>Описание:</b> {desc}<br>"
            elif field == 'url':
                popup_text += f'<a href="{row["url"]}" target="_blank">Открыть на CIAN</a>'
        folium.Marker(
            [row["lat"], row["lng"]],
            popup=folium.Popup(popup_text, max_width=300),
            icon=folium.Icon(color=color, icon=icon)
        ).add_to(marker_cluster)
    return map_obj

# Функция для сетчатой карты
def build_poi_grid_map(poi_df, grid_step=0.01):
    """Строит карту-сетку с преобладающим типом POI в каждой ячейке."""
    if poi_df.empty:
        return None, None
    df = poi_df.copy()
    df['lat_cell'] = (df['lat'] / grid_step).astype(int)
    df['lon_cell'] = (df['lon'] / grid_step).astype(int)
    grouped = df.groupby(['lat_cell', 'lon_cell', 'business_type']).size().reset_index(name='count')
    idx = grouped.groupby(['lat_cell', 'lon_cell'])['count'].transform(max) == grouped['count']
    dominant = grouped[idx].copy()
    dominant = dominant.drop_duplicates(subset=['lat_cell', 'lon_cell'])
    dominant['lat_center'] = (dominant['lat_cell'] + 0.5) * grid_step
    dominant['lon_center'] = (dominant['lon_cell'] + 0.5) * grid_step
    color_map = {
        'cafe': 'red',
        'hotel': 'blue',
        'hostel': 'purple',
        'recreation': 'green',
        'souvenir': 'orange',
        'travel_agency': 'brown',
        'attraction': 'darkgreen'
    }
    dominant['color'] = dominant['business_type'].map(color_map)
    return dominant, color_map

# Боковая панель с фильтрами
with st.sidebar:
    st.markdown("<div class='sidebar-header'>Фильтры</div>", unsafe_allow_html=True)
    st.caption("Настройте параметры для отбора объектов")

    mode_display = {"buy": "Покупка", "rent": "Аренда"}
    selected_mode_display = st.radio(
        "Назначение",
        list(mode_display.values()),
        index=0 if st.session_state.filters['mode'] == 'buy' else 1
    )
    st.session_state.filters['mode'] = [k for k, v in mode_display.items() if v == selected_mode_display][0]

    price_min_all, price_max_all = int(df["price"].min()), int(df["price"].max())
    if st.session_state.filters['price_min'] is None:
        st.session_state.filters['price_min'] = price_min_all
    if st.session_state.filters['price_max'] is None:
        st.session_state.filters['price_max'] = price_max_all

    col1, col2 = st.columns(2)
    with col1:
        price_min = st.number_input("Цена от, ₽", min_value=price_min_all, max_value=price_max_all,
                                    value=st.session_state.filters['price_min'], step=100000)
    with col2:
        price_max = st.number_input("до, ₽", min_value=price_min_all, max_value=price_max_all,
                                    value=st.session_state.filters['price_max'], step=100000)
    st.session_state.filters['price_min'] = price_min
    st.session_state.filters['price_max'] = price_max

    area_min_all, area_max_all = int(df["area"].min()), int(df["area"].max())
    if st.session_state.filters['area_min'] is None:
        st.session_state.filters['area_min'] = area_min_all
    if st.session_state.filters['area_max'] is None:
        st.session_state.filters['area_max'] = area_max_all

    col1, col2 = st.columns(2)
    with col1:
        area_min = st.number_input("Площадь от, м²", min_value=area_min_all, max_value=area_max_all,
                                   value=st.session_state.filters['area_min'], step=10)
    with col2:
        area_max = st.number_input("до, м²", min_value=area_min_all, max_value=area_max_all,
                                   value=st.session_state.filters['area_max'], step=10)
    st.session_state.filters['area_min'] = area_min
    st.session_state.filters['area_max'] = area_max

    # Фильтр по цене за м² только для покупки
    if st.session_state.filters['mode'] == 'buy':
        ppm_min_all, ppm_max_all = int(df["price_per_m2"].min()), int(df["price_per_m2"].max())
        if st.session_state.filters['ppm_min'] is None:
            st.session_state.filters['ppm_min'] = ppm_min_all
        if st.session_state.filters['ppm_max'] is None:
            st.session_state.filters['ppm_max'] = ppm_max_all

        col1, col2 = st.columns(2)
        with col1:
            ppm_min = st.number_input("Цена за м² от, ₽", min_value=ppm_min_all, max_value=ppm_max_all,
                                      value=st.session_state.filters['ppm_min'], step=1000)
        with col2:
            ppm_max = st.number_input("до, ₽", min_value=ppm_min_all, max_value=ppm_max_all,
                                      value=st.session_state.filters['ppm_max'], step=1000)
        st.session_state.filters['ppm_min'] = ppm_min
        st.session_state.filters['ppm_max'] = ppm_max
    else:
        ppm_min = ppm_max = None
        st.session_state.filters['ppm_min'] = None
        st.session_state.filters['ppm_max'] = None
        st.info("Для аренды фильтр по цене за м² не применяется")

    if 'city' in df.columns:
        city_list = ["Все"] + sorted(df["city"].dropna().unique().tolist())
        selected_city = st.selectbox(
            "Город",
            city_list,
            index=city_list.index(st.session_state.filters['city']) if st.session_state.filters['city'] in city_list else 0
        )
        st.session_state.filters['city'] = selected_city
    else:
        selected_city = "Все"

    if selected_city != "Все" and 'city' in df.columns:
        district_options = ["Все"] + sorted(df[df["city"] == selected_city]["district"].dropna().unique().tolist())
    else:
        district_options = ["Все"] + sorted(df["district"].dropna().unique().tolist())
    selected_district = st.selectbox(
        "Район",
        district_options,
        index=district_options.index(st.session_state.filters['district']) if st.session_state.filters['district'] in district_options else 0
    )
    st.session_state.filters['district'] = selected_district

    if "created_at" in df.columns and not df["created_at"].isna().all():
        min_date = df["created_at"].min().date()
        max_date = df["created_at"].max().date()
        if st.session_state.filters['date_range'] is None:
            st.session_state.filters['date_range'] = (min_date, max_date)
        date_range = st.date_input("Дата публикации", st.session_state.filters['date_range'], min_date, max_date)
        if len(date_range) == 2:
            start_date, end_date = date_range
            st.session_state.filters['date_range'] = (start_date, end_date)
        else:
            start_date, end_date = min_date, max_date
    else:
        start_date = end_date = None

    if st.button("Сбросить все фильтры"):
        for key in ['mode', 'price_min', 'price_max', 'area_min', 'area_max',
                    'ppm_min', 'ppm_max', 'city', 'district', 'date_range']:
            st.session_state.filters[key] = None
        st.session_state.filters['mode'] = 'buy'
        st.rerun()

    # Применяем фильтры
    filtered_df = df[
        (df["price"] >= price_min) & (df["price"] <= price_max) &
        (df["area"] >= area_min) & (df["area"] <= area_max)
    ]
    if st.session_state.filters['mode'] == 'buy' and ppm_min is not None and ppm_max is not None:
        filtered_df = filtered_df[
            (filtered_df["price_per_m2"] >= ppm_min) & (filtered_df["price_per_m2"] <= ppm_max)
        ]
    filtered_df = filtered_df[filtered_df["mode"] == st.session_state.filters['mode']]
    if selected_city != "Все" and 'city' in df.columns:
        filtered_df = filtered_df[filtered_df["city"] == selected_city]
    if selected_district != "Все":
        filtered_df = filtered_df[filtered_df["district"] == selected_district]
    if start_date and end_date:
        filtered_df = filtered_df[
            (filtered_df["created_at"].dt.date >= start_date) &
            (filtered_df["created_at"].dt.date <= end_date)
        ]

    st.markdown("---")
    st.metric("Найдено объектов", len(filtered_df))

# ====================== НАВИГАЦИЯ ======================
pages = {
    "Общий обзор": "Главный дашборд",
    "Анализ районов": "Анализ районов",
    "Инвестиционный анализ": "Инвестиционный анализ",
    "Поиск аналогов": "Поиск аналогов",
    "Анализ конкурентов": "Анализ прямых конкурентов",
    "Данные и отчёты": "Данные и отчёты",
}
page = st.sidebar.radio("Перейти к разделу", list(pages.keys()))
page_title = pages[page]
st.header(f"{page_title}")

# ---- ГЛАВНЫЙ ДАШБОРД ----
if page == "Общий обзор":
    st.markdown("""
    <div class="info-box">
    В этом разделе представлена общая статистика по отобранным объектам и интерактивная карта. 
    Вы можете переключать тип карты (кластеры маркеров или тепловая карта по цене) 
    и включать отображение достопримечательностей для ориентира.
    </div>
    """, unsafe_allow_html=True)
    
    # Метрики в зависимости от режима
    if st.session_state.filters['mode'] == 'buy':
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-label'>Количество объектов</div>
                <div class='metric-value'>{len(filtered_df):,}</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            avg_price = int(filtered_df["price"].mean()) if not filtered_df.empty else 0
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-label'>Средняя цена</div>
                <div class='metric-value'>{avg_price:,} ₽</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            avg_ppm = int(filtered_df["price_per_m2"].mean()) if not filtered_df.empty else 0
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-label'>Средняя цена за м²</div>
                <div class='metric-value'>{avg_ppm:,} ₽</div>
            </div>
            """, unsafe_allow_html=True)
    else:  # режим аренды
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-label'>Количество объектов</div>
                <div class='metric-value'>{len(filtered_df):,}</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            avg_rent = int(filtered_df["price"].mean()) if not filtered_df.empty else 0
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-label'>Средняя цена за месяц</div>
                <div class='metric-value'>{avg_rent:,} ₽</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    
    # График топ-10 районов по количеству объектов
    if not filtered_df.empty and 'district' in filtered_df.columns and filtered_df['district'].notna().any():
        district_counts = filtered_df['district'].value_counts().head(10).reset_index()
        district_counts.columns = ['Район', 'Количество']
        fig_bar = px.bar(district_counts, x='Количество', y='Район', orientation='h',
                         title='Топ-10 районов по количеству объектов',
                         color_discrete_sequence=['#1e3c72'])
        st.plotly_chart(fig_bar, width='stretch')
    else:
        st.info("Нет данных по районам")

    st.subheader("Карта объектов")
    if not filtered_df.empty:
        map_type = st.radio("Тип карты", ["Маркеры (кластеры)", "Тепловая карта по цене"], horizontal=True)
        show_attractions = st.checkbox("Показать достопримечательности", value=False)
        center_lat = filtered_df["lat"].mean()
        center_lon = filtered_df["lng"].mean()
        m = create_base_map(center_lat, center_lon)

        if map_type == "Маркеры (кластеры)":
            add_property_markers(m, filtered_df, cluster=True,
                                 popup_fields=['address', 'price', 'area', 'price_per_m2', 'url'],
                                 color='blue')
        else:
            # Тепловая карта только для покупки (есть price_per_m2)
            if st.session_state.filters['mode'] == 'buy':
                heat_data = [[row['lat'], row['lng'], row['price_per_m2']] for _, row in filtered_df.iterrows() if pd.notna(row['price_per_m2'])]
                HeatMap(heat_data, radius=15, blur=10, max_zoom=1).add_to(m)
            else:
                st.warning("Тепловая карта по цене доступна только для режима «Покупка»")
                # Показываем кластеры как запасной вариант
                add_property_markers(m, filtered_df, cluster=True,
                                     popup_fields=['address', 'price', 'area', 'price_per_m2', 'url'],
                                     color='blue')

        if show_attractions and not poi_df.empty:
            attractions = poi_df[poi_df['business_type'] == 'attraction']
            if not attractions.empty:
                for _, row in attractions.iterrows():
                    rating_text = f"{row['rating']:.1f}" if row['rating'] > 0 else "нет отзывов"
                    folium.CircleMarker(
                        location=[row['lat'], row['lon']],
                        radius=3,
                        color='green',
                        fill=True,
                        fill_opacity=0.3,
                        popup=f"<b>{row['name']}</b><br>Рейтинг: {rating_text}",
                        tooltip=row['name']
                    ).add_to(m)

        folium.LayerControl().add_to(m)
        st_folium(m, width=1000, height=500, key="overview_map")
    else:
        st.info("Нет объектов для карты")

    # График средних цен по населённым пунктам — только для покупки
    if st.session_state.filters['mode'] == 'buy' and not filtered_df.empty and 'city' in filtered_df.columns:
        st.subheader("Средняя цена за м² по населённым пунктам")
        city_avg = filtered_df.groupby('city')['price_per_m2'].mean().reset_index()
        city_avg = city_avg.sort_values('price_per_m2', ascending=False)
        fig_city_bar = px.bar(city_avg.head(15), x='price_per_m2', y='city', orientation='h',
                               title='Топ-15 населённых пунктов по цене за м²',
                               labels={'price_per_m2': 'Цена за м², ₽', 'city': 'Населенный пункт'},
                               color_discrete_sequence=['#1e3c72'])
        st.plotly_chart(fig_city_bar, width='stretch')

# ---- Анализ районов ----
elif page == "Анализ районов":
    st.markdown("""
    <div class="info-box">
    <b>Анализ районов по стоимости недвижимости и туристической привлекательности</b><br>
    Таблица отсортирована от самых дешёвых к самым дорогим районам.<br>
    <b>Что означают показатели:</b>
    <ul>
        <li><b>Кол-во объектов</b> — сколько объявлений в районе.</li>
        <li><b>Ср. цена, млн ₽</b> — средняя стоимость объекта (для покупки).</li>
        <li><b>Ср. цена аренды, тыс. ₽/мес</b> — средняя ежемесячная арендная плата (для аренды).</li>
        <li><b>Ср. цена за м², тыс. ₽</b> — средняя цена квадратного метра (для покупки) или расчётная арендная ставка за м² в месяц (для аренды).</li>
        <li><b>Ср. площадь, м²</b> — средняя площадь объектов.</li>
        <li><b>Достопримечательностей</b> — сколько достопримечательностей в районе.</li>
    </ul>
    Вы можете переключать уровень анализа: городские районы (например, «Центральный») или муниципальные районы (например, «Иркутский район»).
    </div>
    """, unsafe_allow_html=True)
    
    if filtered_df.empty or filtered_df["district"].isna().all():
        st.info("Нет данных по районам")
    else:
        level = st.radio("Уровень анализа", ["Городские районы", "Муниципальные районы"], horizontal=True)
        if level == "Городские районы":
            if 'city' in filtered_df.columns and filtered_df['city'].notna().any():
                group_cols = ['city', 'district']
                district_name_col = 'district'
            else:
                group_cols = ['district']
                district_name_col = 'district'
        else:
            if 'municipal_district' in filtered_df.columns:
                group_cols = ['municipal_district']
                district_name_col = 'municipal_district'
            else:
                st.warning("Нет данных о муниципальных районах. Используем городские районы.")
                group_cols = ['city', 'district'] if 'city' in filtered_df.columns else ['district']
                district_name_col = 'district'

        mode = st.session_state.filters['mode']
        
        # Подготовка данных
        if mode == 'buy':
            # Для покупки используем price_per_m2
            district_stats = (
                filtered_df
                .dropna(subset=group_cols)
                .groupby(group_cols)
                .agg(
                    count=("id", "count"),
                    avg_price=("price", "mean"),
                    avg_ppm=("price_per_m2", "mean"),
                    avg_area=("area", "mean")
                )
                .reset_index()
                .sort_values("avg_ppm", ascending=True)
            )
            # Переименовываем колонку с названием района
            if district_name_col != 'district':
                district_stats = district_stats.rename(columns={district_name_col: 'district'})
                district_name_col = 'district'
            # Для графика и таблицы
            price_col = 'avg_ppm'
            price_label = 'Ср. цена за м², тыс. ₽'
            price_display = lambda x: f"{x:.1f}" if pd.notna(x) else "—"
            graph_title = "Топ-10 районов по средней цене за м² (тыс. ₽)"
            graph_xlabel = "Цена за м², тыс. ₽"
            graph_ylabel = "Район"
            box_y = 'price_per_m2'
            box_ylabel = 'Цена за м², тыс. ₽'
        else:  # аренда
            # Для аренды вычисляем цену за м² в месяц (price/area)
            # Сначала копируем, чтобы не менять исходный df
            temp_df = filtered_df.copy()
            temp_df['price_per_m2_rent'] = temp_df['price'] / temp_df['area']
            district_stats = (
                temp_df
                .dropna(subset=group_cols)
                .groupby(group_cols)
                .agg(
                    count=("id", "count"),
                    avg_price=("price", "mean"),
                    avg_ppm_rent=("price_per_m2_rent", "mean"),
                    avg_area=("area", "mean")
                )
                .reset_index()
                .sort_values("avg_price", ascending=True)
            )
            if district_name_col != 'district':
                district_stats = district_stats.rename(columns={district_name_col: 'district'})
                district_name_col = 'district'
            price_col = 'avg_price'
            price_label = 'Ср. цена аренды, тыс. ₽/мес'
            price_display = lambda x: f"{x/1000:.1f}" if pd.notna(x) else "—"
            graph_title = "Топ-10 районов по средней цене аренды (тыс. ₽/мес)"
            graph_xlabel = "Цена аренды, тыс. ₽/мес"
            graph_ylabel = "Район"
            box_y = 'price'
            box_ylabel = 'Цена аренды, тыс. ₽/мес'

        # Добавляем данные о достопримечательностях, если есть city
        if not poi_df.empty and 'city' in poi_df.columns:
            attr_count = poi_df[poi_df['business_type'] == 'attraction'].groupby('city').size().reset_index(name='attraction_count')
            district_stats = district_stats.merge(attr_count, on='city', how='left')
            district_stats['attraction_count'] = district_stats['attraction_count'].fillna(0).astype(int)

        # Формируем таблицу для отображения
        rename_map = {
            "city": "Город",
            "district": "Район",
            "count": "Кол-во объектов",
            "avg_price": "Ср. цена, млн ₽" if mode == 'buy' else "Ср. цена аренды, тыс. ₽/мес",
            "avg_ppm": "Ср. цена за м², тыс. ₽" if mode == 'buy' else "Ср. цена за м², тыс. ₽/мес",
            "avg_area": "Ср. площадь, м²",
            "attraction_count": "Достопримечательностей"
        }
        # Выбираем колонки, которые есть
        available_cols = [c for c in rename_map.keys() if c in district_stats.columns]
        display = district_stats[available_cols].rename(columns={k: rename_map[k] for k in available_cols})
        
        # Форматирование
        if mode == 'buy':
            if "Ср. цена, млн ₽" in display.columns:
                display["Ср. цена, млн ₽"] = (display["Ср. цена, млн ₽"] / 1e6).round(2)
            if "Ср. цена за м², тыс. ₽" in display.columns:
                display["Ср. цена за м², тыс. ₽"] = display["Ср. цена за м², тыс. ₽"].apply(lambda x: f"{x:.1f}" if pd.notna(x) else "—")
        else:
            if "Ср. цена аренды, тыс. ₽/мес" in display.columns:
                display["Ср. цена аренды, тыс. ₽/мес"] = (display["Ср. цена аренды, тыс. ₽/мес"] / 1000).round(1)
            if "Ср. цена за м², тыс. ₽/мес" in display.columns:
                display["Ср. цена за м², тыс. ₽/мес"] = display["Ср. цена за м², тыс. ₽/мес"].apply(lambda x: f"{x:.1f}" if pd.notna(x) else "—")
        if "Ср. площадь, м²" in display.columns:
            display["Ср. площадь, м²"] = display["Ср. площадь, м²"].round(1)
        if "Достопримечательностей" in display.columns:
            display["Достопримечательностей"] = display["Достопримечательностей"].astype(int)

        st.subheader("Сводная таблица по районам (от дешёвых к дорогим)")
        st.dataframe(display, width='stretch', hide_index=True, height=400)

        st.divider()

        col1, col2 = st.columns(2)
        with col1:
            # Топ-10 по цене
            if mode == 'buy':
                top10 = district_stats.nlargest(10, 'avg_ppm')[['district', 'avg_ppm']].copy()
                top10 = top10.dropna(subset=['avg_ppm'])
            else:
                top10 = district_stats.nlargest(10, 'avg_price')[['district', 'avg_price']].copy()
                top10 = top10.dropna(subset=['avg_price'])
            if not top10.empty:
                if 'city' in district_stats.columns:
                    top10 = top10.merge(district_stats[['district', 'city']], on='district', how='left')
                    top10['label'] = top10['city'] + ', ' + top10['district']
                else:
                    top10['label'] = top10['district']
                if mode == 'buy':
                    x_val = 'avg_ppm'
                else:
                    x_val = 'avg_price'
                fig_bar = px.bar(
                    top10,
                    x=x_val,
                    y='label',
                    orientation='h',
                    title=graph_title,
                    labels={x_val: graph_xlabel, 'label': graph_ylabel},
                    color_discrete_sequence=['#1e3c72']
                )
                fig_bar.update_layout(yaxis={'categoryorder': 'total ascending'})
                st.plotly_chart(fig_bar, width='stretch')
            else:
                st.info("Нет данных для отображения топ-10 районов")

        with col2:
            # Распределение цен в топ-10 по количеству объектов
            top_districts = district_stats.nlargest(10, 'count')['district'].tolist()
            box_data = filtered_df[filtered_df[district_name_col].isin(top_districts)]
            if not box_data.empty:
                fig_box = px.box(
                    box_data,
                    x=district_name_col,
                    y=box_y,
                    title="Распределение цен в топ-10 районах",
                    labels={district_name_col: 'Район', box_y: box_ylabel},
                    color_discrete_sequence=['#1e3c72']
                )
                st.plotly_chart(fig_box, width='stretch')
            else:
                st.info("Нет данных для построения распределения")

# ---- ИНВЕСТИЦИОННЫЙ АНАЛИЗ ----
elif page == "Инвестиционный анализ":
    st.markdown("""
    <div class="info-box">
    <b>Цель раздела</b> — оценить выгодность покупки объекта недвижимости для последующей сдачи в аренду.<br>
    Вы можете рассчитать два варианта:
    <ul>
        <li><b>С кредитом</b> — учитывается первоначальный взнос, ставка, срок кредита.</li>
        <li><b>Без кредита</b> — полная оплата своими средствами.</li>
    </ul>
    Для обоих вариантов вы задаёте ожидаемый арендный доход, расходы и прогнозируемый рост стоимости.<br>
    <b>Внимание:</b> анализ доступен только для объектов, выставленных <b>на продажу</b> (режим «Покупка» в фильтрах).
    </div>
    """, unsafe_allow_html=True)

    # Проверка режима фильтра
    if st.session_state.filters['mode'] != 'buy':
        st.warning("Инвестиционный анализ доступен только для объектов в продаже. Пожалуйста, выберите режим «Покупка» в фильтрах.")
    elif filtered_df.empty:
        st.warning("Нет данных для анализа. Измените фильтры.")
    else:
        # Выбор режима
        investment_mode = st.radio("Режим расчёта", ["С кредитом", "Без кредита"], horizontal=True)

        st.subheader("Карта объектов для выбора")
        center_lat = filtered_df["lat"].mean()
        center_lon = filtered_df["lng"].mean()
        m = folium.Map(location=[center_lat, center_lon], zoom_start=12, tiles='CartoDB positron')
        cluster = MarkerCluster(name="Объекты недвижимости").add_to(m)
        for _, row in filtered_df.iterrows():
            popup_html = f"""
            <b>Адрес:</b> {row.get('address', 'н/д')}<br>
            <b>Цена:</b> {row['price']:,.0f} ₽<br>
            <b>Площадь:</b> {row['area']:.1f} м²<br>
            """
            folium.Marker(
                [row["lat"], row["lng"]],
                popup=folium.Popup(popup_html, max_width=300),
                icon=folium.Icon(color='blue', icon='info-sign')
            ).add_to(cluster)
        folium.LayerControl().add_to(m)
        st_folium(m, width=1000, height=400, key="invest_map")

        st.divider()

        st.subheader("Выберите объекты для сравнения (до 3)")
        options = []
        id_map = {}
        for _, row in filtered_df.iterrows():
            label = f"{row.get('address', 'н/д')} ({row.get('city', '')})"
            options.append(label)
            id_map[label] = row['id']
        selected_labels = st.multiselect("Объекты", options, max_selections=3)

        if not selected_labels:
            st.info("Выберите хотя бы один объект из списка.")
        else:
            selected_ids = [id_map[label] for label in selected_labels]
            selected_objects = filtered_df[filtered_df["id"].isin(selected_ids)]

            st.subheader("Выбранные объекты")
            st.dataframe(selected_objects[['address', 'city', 'district', 'price', 'area']], width='stretch')

            with st.expander("Параметры инвестиционного проекта", expanded=True):
                col1, col2 = st.columns(2)
                with col1:
                    if investment_mode == "С кредитом":
                        down_payment_percent = st.number_input("Первоначальный взнос, %", 0, 100, 30,
                                                               help="Процент от цены, который вы оплачиваете сразу")
                        loan_rate = st.number_input("Процентная ставка, %", 0.0, 30.0, 10.0, 0.1,
                                                    help="Годовая ставка по кредиту")
                        loan_term = st.number_input("Срок кредита, лет", 1, 30, 15,
                                                    help="Срок, на который берётся кредит")
                with col2:
                    monthly_rent_income = st.number_input("Планируемый ежемесячный доход от аренды, ₽", 0, 500000, 50000, 1000,
                                                          help="Сколько вы планируете получать арендной платы в месяц")
                    annual_operating_expenses = st.number_input("Годовые расходы, % от дохода", 0, 100, 20,
                                                                 help="Коммунальные услуги, налоги, управление и т.д.")
                    appreciation_rate = st.number_input("Ежегодный рост стоимости, %", 0.0, 20.0, 3.0, 0.1,
                                                        help="Ожидаемый рост цены объекта в год")

            # Дополнительное пояснение для пользователя
            st.markdown("""
            <div class="info-box" style="margin-top: 15px;">
            <b>Что означают показатели:</b><br>
            <ul>
                <li><b>Годовая прибыль после расходов</b> – доход за вычетом налогов, коммуналки и управления (до кредита).</li>
                <li><b>Остаток после выплат банку</b> – если зелёный – вы в плюсе, красный – придётся докладывать свои деньги.</li>
                <li><b>Доходность без кредита</b> – чем выше, тем выгоднее объект (Cap Rate).</li>
                <li><b>Выгода от проекта, млн ₽</b> – если больше 0, проект окупается с запасом (NPV).</li>
                <li><b>Реальная доходность, %</b> – сравните со ставкой по кредиту: если выше, кредит выгоден (IRR).</li>
            </ul>
            </div>
            """, unsafe_allow_html=True)

            results = []
            for _, obj in selected_objects.iterrows():
                price = obj["price"]

                # Общие для обоих режимов
                annual_rent = monthly_rent_income * 12
                operating_expenses = annual_rent * annual_operating_expenses / 100
                net_operating_income = annual_rent - operating_expenses

                if investment_mode == "С кредитом":
                    down_payment = price * down_payment_percent / 100
                    loan_amount = price - down_payment
                    monthly_rate = loan_rate / 100 / 12
                    months = loan_term * 12
                    if monthly_rate > 0:
                        monthly_payment = loan_amount * monthly_rate * (1 + monthly_rate)**months / ((1 + monthly_rate)**months - 1)
                    else:
                        monthly_payment = loan_amount / months
                    cash_flow_before_tax = net_operating_income - monthly_payment * 12
                    years = 10
                    cash_flows = [-down_payment]
                    for t in range(1, years+1):
                        annual_cash = net_operating_income - monthly_payment*12
                        if t == years:
                            sale_price = price * (1 + appreciation_rate/100)**years
                            remaining_loan = loan_amount * max(0, 1 - years/loan_term) if loan_term > years else 0
                            annual_cash += sale_price - remaining_loan
                        cash_flows.append(annual_cash)
                    discount_rate = 0.10
                    npv = sum(cf / (1+discount_rate)**i for i, cf in enumerate(cash_flows))
                    try:
                        irr = np.irr(cash_flows) * 100
                    except:
                        irr = None
                else:  # Без кредита
                    down_payment = price
                    monthly_payment = 0
                    cash_flow_before_tax = net_operating_income
                    years = 10
                    cash_flows = [-down_payment]
                    for t in range(1, years+1):
                        annual_cash = net_operating_income
                        if t == years:
                            sale_price = price * (1 + appreciation_rate/100)**years
                            annual_cash += sale_price
                        cash_flows.append(annual_cash)
                    discount_rate = 0.10
                    npv = sum(cf / (1+discount_rate)**i for i, cf in enumerate(cash_flows))
                    try:
                        irr = np.irr(cash_flows) * 100
                    except:
                        irr = None

                cap_rate = (net_operating_income / price) * 100 if price > 0 else 0
                payback_years = price / annual_rent if annual_rent > 0 else float("inf")

                cash_color = "green" if cash_flow_before_tax > 0 else "red"
                results.append({
                    "Адрес": obj.get('address', 'н/д'),
                    "Цена, ₽": f"{price:,.0f}",
                    "Площадь, м²": obj['area'],
                    "Цена за м², ₽": f"{obj['price_per_m2']:,.0f}" if pd.notna(obj['price_per_m2']) else "—",
                    "Начальные вложения, ₽": f"{down_payment:,.0f}",
                    "Платёж, ₽/мес": f"{monthly_payment:,.0f}" if investment_mode == "С кредитом" else "—",
                    "Годовая прибыль после расходов, ₽": f"{net_operating_income:,.0f}",
                    f"Остаток после выплат банку, ₽/год": f"<span style='color:{cash_color}'>{cash_flow_before_tax:,.0f}</span>",
                    "Доходность без кредита, %": f"{cap_rate:.2f}",
                    "Окупаемость, лет": f"{payback_years:.1f}",
                    "Выгода от проекта, млн ₽": f"{npv/1e6:.2f}",
                    "Реальная доходность, %": f"{irr:.2f}" if irr else "—"
                })

            # Поиск лучших показателей
            best_irr = max((float(r["Реальная доходность, %"]) for r in results if r["Реальная доходность, %"] != "—"), default=None)
            best_npv = max((float(r["Выгода от проекта, млн ₽"]) for r in results if r["Выгода от проекта, млн ₽"] != "—"), default=None)
            best_cap = max((float(r["Доходность без кредита, %"]) for r in results if r["Доходность без кредита, %"] != "—"), default=None)
            best_payback = min((float(r["Окупаемость, лет"]) for r in results if r["Окупаемость, лет"] != "inf"), default=None)

            st.subheader("Сравнительная таблица")
            html_table = '<table style="width:100%; border-collapse:collapse; table-layout:auto;">'
            headers = list(results[0].keys())
            html_table += '<thead>' + ''.join(f'<th style="border:1px solid #ddd;padding:8px;background:#1e3c72;color:white;">{h}</th>' for h in headers) + '</thead><tbody>'
            for r in results:
                html_table += '<tr>'
                for k, v in r.items():
                    style = ""
                    if k == "Реальная доходность, %" and best_irr is not None and v != "—" and float(v) == best_irr:
                        style = ' style="background-color:#d4edda; font-weight:bold;"'
                    elif k == "Выгода от проекта, млн ₽" and best_npv is not None and v != "—" and float(v.replace(",", "")) == best_npv:
                        style = ' style="background-color:#d4edda; font-weight:bold;"'
                    elif k == "Доходность без кредита, %" and best_cap is not None and v != "—" and float(v) == best_cap:
                        style = ' style="background-color:#d4edda; font-weight:bold;"'
                    elif k == "Окупаемость, лет" and best_payback is not None and v != "inf" and float(v) == best_payback:
                        style = ' style="background-color:#d4edda; font-weight:bold;"'
                    html_table += f'<td{style}>{v}</td>'
                html_table += '</tr>'
            html_table += '</tbody></table>'
            st.write(html_table, unsafe_allow_html=True)

            if st.button("Сформировать отчёт (текст)"):
                report = f"Инвестиционный анализ объектов ({investment_mode})\n\n"
                for r in results:
                    report += f"Объект {r['Адрес']}:\n"
                    for k, v in r.items():
                        if k != "Адрес":
                            report += f"  {k}: {v}\n"
                    report += "\n"
                st.download_button("Скачать отчёт", data=report, file_name="invest_report.txt")

# ---- Анализ аналогов ----   
elif page == "Поиск аналогов":
    # Ограничиваем только покупкой
    if st.session_state.filters['mode'] != 'buy':
        st.warning("Поиск аналогов доступен только для объектов в продаже. Пожалуйста, выберите режим «Покупка» в фильтрах.")
    elif filtered_df.empty:
        st.warning("Нет данных для анализа. Измените фильтры.")
    else:
        st.markdown("""
        <div class="info-box">
        <b>Цель раздела</b> — найти объекты, похожие на выбранный по площади и цене за м².<br>
        <b>Как использовать:</b>
        <ol>
            <li>Выберите интересующий объект из списка.</li>
            <li>Задайте допустимые отклонения по площади и цене за м² (в процентах).</li>
            <li>При желании ограничьте поиск радиусом от выбранного объекта (в км).</li>
            <li>Система покажет объекты, попадающие в заданные диапазоны, отсортированные по сумме относительных отклонений.</li>
        </ol>
        <b>Чем меньше значение в колонке «Отклонение»</b>, тем объект ближе по параметрам.
        </div>
        """, unsafe_allow_html=True)

        # Карта всех объектов (для наглядности)
        st.subheader("Карта доступных объектов")
        center_lat = filtered_df["lat"].mean()
        center_lon = filtered_df["lng"].mean()
        m = folium.Map(location=[center_lat, center_lon], zoom_start=12, tiles='CartoDB positron')
        cluster = MarkerCluster(name="Объекты недвижимости").add_to(m)
        for _, row in filtered_df.iterrows():
            popup_html = f"""
            <b>ID:</b> {row['id']}<br>
            <b>Адрес:</b> {row.get('address', 'н/д')}<br>
            <b>Цена:</b> {row['price']:,.0f} ₽<br>
            <b>Площадь:</b> {row['area']:.1f} м²<br>
            <b>Цена за м²:</b> {f"{row['price_per_m2']:,.0f}" if pd.notna(row['price_per_m2']) else "—"} ₽<br>
            <a href="{row['url']}" target="_blank">Открыть на CIAN</a>
            """
            folium.Marker(
                [row["lat"], row["lng"]],
                popup=folium.Popup(popup_html, max_width=300),
                icon=folium.Icon(color='blue', icon='info-sign')
            ).add_to(cluster)
        folium.LayerControl().add_to(m)
        st_folium(m, width=1000, height=400, key="analogs_map_all")

        st.divider()

        # Выбор объекта из списка
        object_options = []
        id_map = {}
        for _, row in filtered_df.iterrows():
            label = f"{row.get('address', 'н/д')} ({row.get('city', '')})"
            object_options.append(label)
            id_map[label] = row['id']
        selected_label = st.selectbox("Выберите объект для поиска аналогов", object_options)
        selected_id = id_map[selected_label]
        base_obj = filtered_df[filtered_df["id"] == selected_id].iloc[0]

        st.subheader("Базовый объект")
        price_per_m2 = base_obj['price_per_m2'] if pd.notna(base_obj['price_per_m2']) else 0
        st.write(f"**ID:** {base_obj['id']}  \n**Адрес:** {base_obj.get('address', 'н/д')}  \n**Цена:** {base_obj['price']:,.0f} ₽  \n**Площадь:** {base_obj['area']} м²  \n**Цена за м²:** {price_per_m2:,.0f} ₽")

        # Настройка фильтров
        st.markdown("### Настройка фильтров")
        col1, col2, col3 = st.columns(3)
        with col1:
            area_deviation = st.slider("Допустимое отклонение по площади, %", 0, 100, 30, step=5)
        with col2:
            price_deviation = st.slider("Допустимое отклонение по цене за м², %", 0, 100, 30, step=5)
        with col3:
            use_distance = st.checkbox("Ограничить поиск по расстоянию", value=False)
            if use_distance:
                max_distance_km = st.slider("Максимальное расстояние от выбранного объекта, км", 1, 100, 10, step=1)

        # Функция для вычисления расстояния между точками (гаверсинус)
        def haversine_distance(lat1, lon1, lat2, lon2):
            R = 6371  # радиус Земли в км
            dlat = np.radians(lat2 - lat1)
            dlon = np.radians(lon2 - lon1)
            a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2
            c = 2 * np.arcsin(np.sqrt(a))
            return R * c

        # Применяем фильтры
        min_area = base_obj['area'] * (1 - area_deviation/100)
        max_area = base_obj['area'] * (1 + area_deviation/100)
        min_price = price_per_m2 * (1 - price_deviation/100)
        max_price = price_per_m2 * (1 + price_deviation/100)

        # Фильтрация по площади и цене
        filtered_work = filtered_df[
            (filtered_df['area'] >= min_area) & (filtered_df['area'] <= max_area) &
            (filtered_df['price_per_m2'] >= min_price) & (filtered_df['price_per_m2'] <= max_price)
        ]

        if filtered_work.empty:
            st.warning("Нет объектов, попадающих в заданные диапазоны. Попробуйте увеличить отклонения.")
            st.stop()

        st.info(f"Найдено объектов по критериям площади и цены: {len(filtered_work)}")

        # Фильтрация по расстоянию (если включена)
        if use_distance:
            base_lat, base_lon = base_obj['lat'], base_obj['lng']
            # Добавляем колонку расстояния
            filtered_work['distance_km'] = filtered_work.apply(
                lambda row: haversine_distance(base_lat, base_lon, row['lat'], row['lng']), axis=1
            )
            filtered_work = filtered_work[filtered_work['distance_km'] <= max_distance_km]
            if filtered_work.empty:
                st.warning("Нет объектов в заданном радиусе. Увеличьте радиус или отключите фильтр.")
                st.stop()
            st.info(f"После фильтрации по расстоянию осталось: {len(filtered_work)} объектов")

        # Исключаем сам базовый объект
        filtered_work = filtered_work[filtered_work['id'] != selected_id]

        if filtered_work.empty:
            st.warning("Нет объектов, отличных от выбранного, удовлетворяющих условиям.")
            st.stop()

        # Сортировка по сумме относительных отклонений
        filtered_work['area_dev'] = abs(filtered_work['area'] - base_obj['area']) / base_obj['area'] * 100
        filtered_work['price_dev'] = abs(filtered_work['price_per_m2'] - price_per_m2) / price_per_m2 * 100
        filtered_work['total_dev'] = filtered_work['area_dev'] + filtered_work['price_dev']
        filtered_work = filtered_work.sort_values('total_dev').head(20)

        # Отображение таблицы
        st.subheader("Топ-20 похожих объектов")
        display_cols = ['id', 'address', 'city', 'district', 'price', 'area', 'price_per_m2', 'total_dev', 'url']
        display_cols = [c for c in display_cols if c in filtered_work.columns]
        rename_dict = {
            'id': 'ID',
            'address': 'Адрес',
            'city': 'Город',
            'district': 'Район',
            'price': 'Цена, ₽',
            'area': 'Площадь, м²',
            'price_per_m2': 'Цена за м², ₽',
            'total_dev': 'Отклонение, %',
            'url': 'Ссылка'
        }
        display_similar = filtered_work[display_cols].rename(columns=rename_dict)

        # Форматирование
        if 'Цена, ₽' in display_similar.columns:
            display_similar['Цена, ₽'] = display_similar['Цена, ₽'].apply(lambda x: f"{x:,.0f}" if pd.notna(x) else "—")
        if 'Цена за м², ₽' in display_similar.columns:
            display_similar['Цена за м², ₽'] = display_similar['Цена за м², ₽'].apply(lambda x: f"{x:,.0f}" if pd.notna(x) else "—")
        if 'Отклонение, %' in display_similar.columns:
            display_similar['Отклонение, %'] = display_similar['Отклонение, %'].apply(lambda x: f"{x:.1f}%")
        if 'Ссылка' in display_similar.columns:
            display_similar['Ссылка'] = display_similar['Ссылка'].apply(lambda x: f'<a href="{x}" target="_blank">Открыть</a>' if pd.notna(x) else "—")

        st.write(display_similar.to_html(escape=False), unsafe_allow_html=True)

        # Карта с базовым объектом и найденными
        if not filtered_work.empty:
            st.subheader("Расположение объектов")
            map_data = pd.concat([base_obj.to_frame().T, filtered_work])
            center_lat = map_data["lat"].mean()
            center_lon = map_data["lng"].mean()
            m2 = folium.Map(location=[center_lat, center_lon], zoom_start=12, tiles='CartoDB positron')
            folium.Marker(
                [base_obj["lat"], base_obj["lng"]],
                popup=f"<b>ID:</b> {base_obj['id']}<br><b>Базовый объект</b><br>{base_obj.get('address', 'н/д')}",
                icon=folium.Icon(color="red", icon="star")
            ).add_to(m2)
            for _, row in filtered_work.iterrows():
                popup = f"<b>ID:</b> {row['id']}<br><b>Адрес:</b> {row.get('address', 'н/д')}<br>Отклонение: {row['total_dev']:.1f}%<br><a href='{row['url']}' target='_blank'>CIAN</a>"
                folium.Marker(
                    [row["lat"], row["lng"]],
                    popup=popup,
                    icon=folium.Icon(color="blue", icon="info-sign")
                ).add_to(m2)
            st_folium(m2, width=800, height=500, key="analogs_map_result")

# ---- АНАЛИЗ ТУРИСТИЧЕСКОЙ ИНФРАСТРУКТУРЫ ----
elif page == "Анализ конкурентов":
    st.markdown("""
    <div class="info-box">
    <b>Что показывает эта карта:</b> Цветные точки — туристические объекты (кафе, отели, достопримечательности и т.д.).<br>
    Чёрные точки — объекты недвижимости из текущей выборки (с учётом ваших фильтров).<br>
    Вы можете включить/отключить отображение объектов недвижимости.
    </div>
    """, unsafe_allow_html=True)

    if poi_df.empty:
        st.warning("Нет данных о POI. Запустите build_poi_master.py")
    else:
        # Принудительно преобразуем координаты в float
        poi_df['lat'] = pd.to_numeric(poi_df['lat'], errors='coerce')
        poi_df['lon'] = pd.to_numeric(poi_df['lon'], errors='coerce')
        poi_df = poi_df.dropna(subset=['lat', 'lon'])

        # Если нет города, просто показываем все точки
        cities = ["Все"] + sorted(poi_df['city'].dropna().unique().tolist()) if 'city' in poi_df.columns else ["Все"]
        selected_city = st.selectbox("Город", cities)
        if selected_city != "Все" and 'city' in poi_df.columns:
            grid_poi = poi_df[poi_df['city'] == selected_city].copy()
        else:
            grid_poi = poi_df.copy()

        if grid_poi.empty:
            st.warning("Нет объектов в выбранном городе")
        else:
            # Опция ограничения количества POI для производительности
            max_poi_to_show = st.slider("Максимальное количество POI для отображения", 100, 5000, 2000, step=100)
            if len(grid_poi) > max_poi_to_show:
                grid_poi = grid_poi.sample(n=max_poi_to_show, random_state=42)

            # Статистика по городу
            st.subheader(f"Статистика по городу {selected_city if selected_city != 'Все' else 'всем'}")
            type_counts = grid_poi['business_type'].value_counts().reset_index()
            type_counts.columns = ['Тип', 'Количество']
            type_counts['Тип'] = type_counts['Тип'].map({
                'cafe': 'Кафе/рестораны',
                'hotel': 'Отели',
                'hostel': 'Хостелы',
                'recreation': 'Базы отдыха/спорт',
                'souvenir': 'Сувенирные магазины',
                'travel_agency': 'Турагентства',
                'attraction': 'Достопримечательности'
            })
            col1, col2 = st.columns(2)
            with col1:
                st.dataframe(type_counts, width='stretch', hide_index=True)
            with col2:
                fig_pie = px.pie(type_counts, values='Количество', names='Тип',
                                 title='Распределение типов POI',
                                 color_discrete_sequence=px.colors.qualitative.Set2)
                st.plotly_chart(fig_pie, width='stretch')

            st.divider()

            # Построение карты
            center_lat = grid_poi['lat'].mean()
            center_lon = grid_poi['lon'].mean()
            m = folium.Map(location=[center_lat, center_lon], zoom_start=10, tiles='CartoDB positron')

            # Цвета для типов POI
            color_map = {
                'cafe': 'red',
                'hotel': 'blue',
                'hostel': 'purple',
                'recreation': 'green',
                'souvenir': 'orange',
                'travel_agency': 'brown',
                'attraction': 'darkgreen'
            }

            # Добавляем POI точками
            for _, row in grid_poi.iterrows():
                business_type = row['business_type']
                color = color_map.get(business_type, 'gray')
                rating_text = f"{row['rating']:.1f}" if row['rating'] > 0 else "нет отзывов"
                popup = f"<b>{row['name']}</b><br>Тип: {business_type}<br>Рейтинг: {rating_text}"
                folium.CircleMarker(
                    location=[row['lat'], row['lon']],
                    radius=4,
                    color=color,
                    fill=True,
                    fill_opacity=0.7,
                    popup=folium.Popup(popup, max_width=250),
                    tooltip=row['name']
                ).add_to(m)

            # Добавляем объекты недвижимости (чёрные точки) с возможностью скрыть
            show_properties = st.checkbox("Показать объекты недвижимости", value=True)
            if show_properties and not filtered_df.empty:
                # Фильтруем объекты недвижимости по городу, если выбран конкретный
                if selected_city != "Все" and 'city' in filtered_df.columns:
                    prop_df = filtered_df[filtered_df['city'] == selected_city]
                else:
                    prop_df = filtered_df
                for _, row in prop_df.iterrows():
                    popup = f"""
                    <b>Адрес:</b> {row.get('address', 'н/д')}<br>
                    <b>Цена:</b> {row['price']:,.0f} ₽<br>
                    <b>Площадь:</b> {row['area']:.1f} м²<br>
                    <a href="{row['url']}" target="_blank">Открыть на CIAN</a>
                    """
                    folium.CircleMarker(
                        location=[row['lat'], row['lng']],
                        radius=2,
                        color='black',
                        fill=True,
                        fill_opacity=0.6,
                        popup=folium.Popup(popup, max_width=250),
                        tooltip=f"{row.get('address', 'н/д')[:50]}"
                    ).add_to(m)

            # Легенда
            legend_html = '''
            <div style="position: fixed; bottom: 30px; right: 30px; z-index: 1000; background-color: white; padding: 10px; border-radius: 5px; border: 1px solid gray; font-size: 12px;">
            <b>Типы POI:</b><br>
            <span style="color: red;">●</span> Кафе/рестораны<br>
            <span style="color: blue;">●</span> Отели<br>
            <span style="color: purple;">●</span> Хостелы<br>
            <span style="color: green;">●</span> Базы отдыха/спорт<br>
            <span style="color: orange;">●</span> Сувениры<br>
            <span style="color: brown;">●</span> Турагентства<br>
            <span style="color: darkgreen;">●</span> Достопримечательности<br>
            <span style="color: black;">●</span> Объекты недвижимости
            </div>
            '''
            m.get_root().html.add_child(folium.Element(legend_html))

            folium.LayerControl().add_to(m)
            st_folium(m, width=1000, height=600, key="tourist_map")

            # Кнопка для скачивания данных POI
            if st.button("Скачать данные POI (CSV)"):
                available_cols = [c for c in ['name', 'business_type', 'city', 'address', 'rating', 'reviews_number', 'lat', 'lon'] if c in grid_poi.columns]
                csv_data = grid_poi[available_cols].to_csv(index=False).encode('utf-8')
                st.download_button(
                    "Скачать CSV",
                    data=csv_data,
                    file_name=f"poi_{selected_city}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )

# ---- ДАННЫЕ И ОТЧЁТЫ ----
elif page == "Данные и отчёты":
    st.markdown("""
    <div class="info-box">
    Здесь вы можете просмотреть исходные данные (без технических идентификаторов) и скачать отчёт в формате HTML, который содержит карту с объектами и таблицу.
    </div>
    """, unsafe_allow_html=True)
    
    if filtered_df.empty:
        st.info("Нет данных")
    else:
        all_cols = filtered_df.columns.tolist()
        col_labels = {
            "mode": "Тип сделки",
            "price": "Цена, ₽",
            "price_per_m2": "Цена за м², ₽",
            "area": "Площадь, м²",
            "address": "Адрес",
            "city": "Город",
            "district": "Район",
            "lat": "Широта",
            "lng": "Долгота",
            "url": "Ссылка",
            "description": "Описание"
        }
        default_cols = ["address", "city", "district", "price", "price_per_m2", "area"]
        available_defaults = [c for c in default_cols if c in filtered_df.columns]
        selected_cols = st.multiselect("Колонки для отображения", all_cols, default=available_defaults,
                                       format_func=lambda x: col_labels.get(x, x))
        if not selected_cols:
            selected_cols = all_cols[:5]
        display_df = filtered_df[selected_cols].copy()
        # Заменяем NaN на прочерк в price_per_m2
        if 'price_per_m2' in display_df.columns:
            display_df['price_per_m2'] = display_df['price_per_m2'].apply(lambda x: f"{x:,.0f} ₽" if pd.notna(x) else "—")
        display_df.rename(columns={c: col_labels.get(c, c) for c in selected_cols}, inplace=True)
        st.dataframe(display_df, width='stretch', hide_index=True)
        csv = display_df.to_csv(index=False).encode('utf-8')
        st.download_button("Скачать как CSV", data=csv,
                           file_name=f"objects_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv", mime="text/csv")

        if st.button("Сформировать HTML‑отчёт"):
            center_lat = filtered_df['lat'].mean()
            center_lon = filtered_df['lng'].mean()
            m = create_base_map(center_lat, center_lon)
            add_property_markers(m, filtered_df, cluster=True,
                                 popup_fields=['address', 'price', 'area', 'price_per_m2', 'url'],
                                 color='blue')
            map_html = m.get_root().render()
            report_html = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <meta charset="UTF-8">
                <title>Отчёт о недвижимости</title>
                <style>
                    body {{ font-family: Arial, sans-serif; margin: 20px; }}
                    h1, h2 {{ color: #1e3c72; }}
                    table {{ border-collapse: collapse; width: 100%; margin-top: 20px; }}
                    th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                    th {{ background-color: #1e3c72; color: white; }}
                </style>
            </head>
            <body>
                <h1>Отчёт о недвижимости</h1>
                {map_html}
                <hr>
                <h2>Таблица объектов</h2>
                {display_df.to_html(index=False, escape=False)}
            </body>
            </html>
            """
            st.download_button("Скачать отчёт (HTML)", data=report_html, file_name="report.html", mime="text/html")

