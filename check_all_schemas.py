"""
public-схема оказалась пустой — проверяем, нет ли таблиц в других схемах
(может быть, Морозов создал их не в public), и заодно смотрим, что
вообще есть в базе: список всех схем, всех таблиц по всем схемам,
какой пользователь подключён и к какой базе.

Использование: та же переменная подключения, что и раньше.
    export DATABASE_URL="postgresql://postgres:<пароль>@trolley.proxy.rlwy.net:<порт>/railway"
    python3 check_all_schemas.py
"""

import os
import sys

try:
    import psycopg2
except ImportError:
    print("Нужен psycopg2: pip install psycopg2-binary --break-system-packages")
    sys.exit(1)

DATABASE_URL = os.environ.get("DATABASE_URL")
if not DATABASE_URL:
    print("Задай переменную окружения DATABASE_URL.")
    sys.exit(1)


def main():
    conn = psycopg2.connect(DATABASE_URL)
    cur = conn.cursor()

    print("=" * 70)
    print("К ЧЕМУ РЕАЛЬНО ПОДКЛЮЧИЛИСЬ")
    print("=" * 70)
    cur.execute("SELECT current_database(), current_user, current_schema();")
    db, user, schema = cur.fetchone()
    print(f"База данных:      {db}")
    print(f"Пользователь:     {user}")
    print(f"Текущая схема:    {schema}")

    print(f"\n{'=' * 70}")
    print("ВСЕ СХЕМЫ В БАЗЕ (кроме системных pg_*/information_schema)")
    print("=" * 70)
    cur.execute("""
        SELECT schema_name
        FROM information_schema.schemata
        WHERE schema_name NOT LIKE 'pg_%'
          AND schema_name != 'information_schema'
        ORDER BY schema_name;
    """)
    schemas = [row[0] for row in cur.fetchall()]
    for s in schemas:
        print(f"  {s}")

    print(f"\n{'=' * 70}")
    print("ВСЕ ТАБЛИЦЫ ПО ВСЕМ НЕСИСТЕМНЫМ СХЕМАМ")
    print("=" * 70)
    cur.execute("""
        SELECT table_schema, table_name
        FROM information_schema.tables
        WHERE table_schema NOT LIKE 'pg_%'
          AND table_schema != 'information_schema'
        ORDER BY table_schema, table_name;
    """)
    rows = cur.fetchall()
    if not rows:
        print("  Таблиц нет вообще ни в одной несистемной схеме.")
        print("  База данных пуста — таблицы ещё не созданы.")
    else:
        for schema_name, table_name in rows:
            print(f"  {schema_name}.{table_name}")

    cur.close()
    conn.close()


if __name__ == "__main__":
    main()