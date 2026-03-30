from db import engine

with engine.connect() as conn:
    print("Подключение к PostgreSQL через pgAdmin работает")