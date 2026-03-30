import time
from datetime import datetime
from playwright.sync_api import sync_playwright
from sqlalchemy import text, inspect
from db import engine

REGION_IDS = [4572]

MODES = {
    "buy": {
        "_type": "commercialsale",
        "offer_type": ["offices"],
        "ready_business_type": [1],
        "url_prefix": "https://irkutsk.cian.ru/sale/commercial/"
    },
    "rent": {
        "_type": "commercialrent",
        "offer_type": ["rent"],
        "ready_business_type": None,
        "url_prefix": "https://irkutsk.cian.ru/rent/commercial/"
    }
}

def try_float(v):
    try:
        return float(v)
    except:
        return None

def clean_text(value):
    if isinstance(value, str):
        return value.replace("\n", " ").replace("\r", " ").replace(",", ".").strip()
    return value

def safe_get(d, path, default=None):
    for key in path:
        if isinstance(d, dict):
            d = d.get(key)
        else:
            return default
    return d

def ensure_column(table, column_name, column_type):
    insp = inspect(engine)
    columns = [col['name'] for col in insp.get_columns(table)]
    if column_name not in columns:
        with engine.begin() as conn:
            conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column_name} {column_type}"))
            print(f"Добавлена колонка {column_name} в таблицу {table}")

def create_tables():
    with engine.begin() as conn:
        conn.execute(text("""
        CREATE TABLE IF NOT EXISTS offers (
            id BIGINT PRIMARY KEY,
            mode TEXT,
            price FLOAT,
            price_per_m2 FLOAT,
            area FLOAT,
            address TEXT,
            lat FLOAT,
            lng FLOAT,
            url TEXT,
            description TEXT,
            city TEXT,
            district TEXT,
            property_type TEXT,
            ready_business_type TEXT,
            created_at TIMESTAMP
        );
        """))
        conn.execute(text("""
        CREATE TABLE IF NOT EXISTS offers_archive (
            LIKE offers INCLUDING ALL,
            archived_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """))
    ensure_column("offers_archive", "property_type", "TEXT")
    ensure_column("offers_archive", "ready_business_type", "TEXT")
    ensure_column("offers_archive", "archived_at", "TIMESTAMP DEFAULT CURRENT_TIMESTAMP")

def archive_offers():
    """Переносит текущие данные из offers в offers_archive, затем очищает offers."""
    with engine.begin() as conn:
        result = conn.execute(text("SELECT COUNT(*) FROM offers"))
        count = result.scalar()
        if count == 0:
            print("Нет данных для архивации.")
            return

        insp = inspect(engine)
        archive_cols = [col['name'] for col in insp.get_columns('offers_archive') if col['name'] != 'archived_at']
        offers_cols = [col['name'] for col in insp.get_columns('offers')]
        common_cols = [c for c in archive_cols if c in offers_cols]
        if not common_cols:
            print("Нет общих колонок для архивации.")
            return

        cols_str = ", ".join(common_cols)
        select_cols = ", ".join(f"offers.{c}" for c in common_cols)
        insert_sql = f"""
            INSERT INTO offers_archive ({cols_str})
            SELECT {select_cols}
            FROM offers
        """
        conn.execute(text(insert_sql))
        print(f"Заархивировано {count} записей.")

        conn.execute(text("TRUNCATE TABLE offers RESTART IDENTITY"))
        print("Таблица offers очищена.")

def save_offer(conn, offer):
    conn.execute(text("""
        INSERT INTO offers (
            id, mode, price, price_per_m2,
            area, address, lat, lng, url, description,
            city, district, property_type, ready_business_type, created_at
        ) VALUES (
            :id, :mode, :price, :price_per_m2,
            :area, :address, :lat, :lng, :url, :description,
            :city, :district, :property_type, :ready_business_type, :created_at
        )
        ON CONFLICT (id) DO NOTHING
    """), offer)

def main():
    create_tables()
    
    # 1. Архивация старых данных перед сбором новых
    archive_offers()
    
    total_saved = 0

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=False)
            page = browser.new_page()
            page.set_extra_http_headers({
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
                "Referer": "https://irkutsk.cian.ru/"
            })

            print("Открываю CIAN. Если будет капча — реши её вручную.")
            page.goto("https://irkutsk.cian.ru")
            page.wait_for_timeout(8000)

            with engine.begin() as conn:
                for mode, cfg in MODES.items():
                    print(f"\n=== РЕЖИМ: {mode.upper()} ===")

                    for region in REGION_IDS:
                        print(f"Регион {region}")
                        page_num = 1
                        empty_pages = 0

                        while True:
                            json_query = {
                                "_type": cfg["_type"],
                                "region": {"type": "terms", "value": [region]},
                                "offer_type": {"type": "terms", "value": cfg["offer_type"]},
                                "page": {"type": "term", "value": page_num},
                                "sort": {"type": "term", "value": "creation_date_desc"}
                            }
                            if cfg["ready_business_type"] is not None:
                                json_query["ready_business_types"] = {"type": "terms", "value": cfg["ready_business_type"]}

                            payload = {"jsonQuery": json_query}

                            response = page.evaluate("""
                            async payload => {
                                const r = await fetch(
                                    "https://api.cian.ru/commercial-search-offers/desktop/v1/offers/get-offers/",
                                    {
                                        method: "POST",
                                        headers: {"Content-Type": "application/json"},
                                        body: JSON.stringify(payload)
                                    }
                                );
                                return r.json();
                            }
                            """, payload)

                            if response.get("status") != "ok":
                                print(f"Ошибка API: {response.get('status')}")
                                break

                            offers = response.get("data", {}).get("offersSerialized", [])
                            if not offers:
                                empty_pages += 1
                                if empty_pages >= 2:
                                    print("Две пустые страницы подряд — завершаем сбор.")
                                    break
                                else:
                                    print("Пустая страница, продолжаем...")
                                    page_num += 1
                                    time.sleep(1)
                                    continue
                            else:
                                empty_pages = 0

                            for item in offers:
                                offer_id = item.get("id")
                                if not offer_id:
                                    continue

                                price = safe_get(item, ["bargainTerms", "priceRur"])
                                area_str = item.get("totalArea")
                                area = try_float(area_str) if area_str else None
                                
                                # Для аренды не вычисляем цену за м²
                                if mode == "buy":
                                    price_per_m2 = price / area if price and area else None
                                else:
                                    price_per_m2 = None

                                url = item.get("fullUrl")
                                address = clean_text(safe_get(item, ["geo", "userInput"]))
                                description = clean_text(item.get("description"))

                                lat = safe_get(item, ["geo", "coordinates", "lat"])
                                lng = safe_get(item, ["geo", "coordinates", "lng"])
                                created_at = None
                                ts = item.get("addedTimestamp")
                                if ts:
                                    created_at = datetime.fromtimestamp(ts)

                                city = None
                                district = None
                                geo_address = safe_get(item, ["geo", "address"], [])
                                for addr_part in geo_address:
                                    if addr_part.get("geoType") == "location" and addr_part.get("locationTypeId") == 1:
                                        city = addr_part.get("name")
                                    if addr_part.get("geoType") == "district":
                                        district = addr_part.get("name")

                                property_type = item.get("officeType")
                                ready_business = item.get("readyBusinessType")

                                offer = {
                                    "id": offer_id,
                                    "mode": mode,
                                    "price": price,
                                    "price_per_m2": price_per_m2,
                                    "area": area,
                                    "address": address,
                                    "lat": lat,
                                    "lng": lng,
                                    "url": url,
                                    "description": description,
                                    "city": city,
                                    "district": district,
                                    "property_type": property_type,
                                    "ready_business_type": ready_business,
                                    "created_at": created_at
                                }

                                save_offer(conn, offer)
                                total_saved += 1

                            print(f"Страница {page_num}, получено {len(offers)}")
                            page_num += 1
                            time.sleep(1)

            browser.close()

        print(f"\nГотово. Всего сохранено новых объявлений: {total_saved}")

    except Exception as e:
        print("ОШИБКА ПРИ ПАРСИНГЕ:", e)
        raise

if __name__ == "__main__":
    main()