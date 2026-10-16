"""
Разведка схемы catalog — там реально лежат таблицы (public оказалась
пустой). Печатает колонки/типы/ключи/число строк/примеры для каждой
таблицы схемы catalog, чтобы спроектировать код подключения матчера
под реальную структуру.

Использование: та же переменная подключения, что и раньше.
    python3 inspect_catalog_schema.py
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

SCHEMA = "catalog"


def main():
    conn = psycopg2.connect(DATABASE_URL)
    cur = conn.cursor()

    cur.execute("""
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = %s
        ORDER BY table_name;
    """, (SCHEMA,))
    tables = [row[0] for row in cur.fetchall()]

    for table in tables:
        print(f"\n{'=' * 70}")
        print(f"ТАБЛИЦА: {SCHEMA}.{table}")
        print(f"{'=' * 70}")

        cur.execute("""
            SELECT column_name, data_type, is_nullable, column_default
            FROM information_schema.columns
            WHERE table_schema = %s AND table_name = %s
            ORDER BY ordinal_position;
        """, (SCHEMA, table))
        print("\nКолонки:")
        for col_name, data_type, is_nullable, default in cur.fetchall():
            null_marker = "NULL" if is_nullable == "YES" else "NOT NULL"
            default_marker = f" DEFAULT {default}" if default else ""
            print(f"  {col_name:30s} {data_type:20s} {null_marker}{default_marker}")

        cur.execute("""
            SELECT kcu.column_name
            FROM information_schema.table_constraints tc
            JOIN information_schema.key_column_usage kcu
              ON tc.constraint_name = kcu.constraint_name AND tc.table_schema = kcu.table_schema
            WHERE tc.table_schema = %s AND tc.table_name = %s
              AND tc.constraint_type = 'PRIMARY KEY';
        """, (SCHEMA, table))
        pk = [row[0] for row in cur.fetchall()]
        if pk:
            print(f"\nPrimary key: {', '.join(pk)}")

        cur.execute("""
            SELECT
                kcu.column_name,
                ccu.table_schema AS foreign_schema,
                ccu.table_name AS foreign_table,
                ccu.column_name AS foreign_column
            FROM information_schema.table_constraints tc
            JOIN information_schema.key_column_usage kcu
              ON tc.constraint_name = kcu.constraint_name AND tc.table_schema = kcu.table_schema
            JOIN information_schema.constraint_column_usage ccu
              ON tc.constraint_name = ccu.constraint_name
            WHERE tc.table_schema = %s AND tc.table_name = %s
              AND tc.constraint_type = 'FOREIGN KEY';
        """, (SCHEMA, table))
        fks = cur.fetchall()
        if fks:
            print("\nForeign keys:")
            for col, fschema, ftable, fcol in fks:
                print(f"  {col} -> {fschema}.{ftable}.{fcol}")

        cur.execute(f'SELECT COUNT(*) FROM "{SCHEMA}"."{table}";')
        count = cur.fetchone()[0]
        print(f"\nСтрок в таблице: {count}")

        if count > 0:
            cur.execute(f'SELECT * FROM "{SCHEMA}"."{table}" LIMIT 2;')
            col_names = [desc[0] for desc in cur.description]
            rows = cur.fetchall()
            print("\nПримеры строк (до 2):")
            for row in rows:
                print("  " + str(dict(zip(col_names, row))))

    cur.close()
    conn.close()
    print(f"\n{'=' * 70}")
    print("Готово. Пришли этот вывод целиком — спроектирую код подключения.")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()