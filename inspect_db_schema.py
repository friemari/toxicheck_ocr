"""
Разведка схемы БД на Railway перед тем, как писать код подключения
матчера к ней — печатает все таблицы, их колонки, типы, ключи и по
несколько примеров строк из каждой, чтобы понять реальную структуру,
а не гадать.

Использование:
    pip install psycopg2-binary --break-system-packages   # если ещё не стоит
    export DATABASE_URL="postgresql://postgres:<пароль>@<хост>.railway.app:<порт>/railway"
    python3 inspect_db_schema.py

ВАЖНО: не хардкодь строку подключения в этом файле и не коммить её в
репозиторий — передавай через переменную окружения, как показано выше.
Если сейчас для скорости вставишь пароль прямо в код, чтобы проверить —
не забудь убрать перед коммитом/отправкой мне файла.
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
    print("Задай переменную окружения DATABASE_URL (см. docstring наверху файла).")
    sys.exit(1)


def main():
    conn = psycopg2.connect(DATABASE_URL)
    cur = conn.cursor()

    print("=" * 70)
    print("ТАБЛИЦЫ В СХЕМЕ public")
    print("=" * 70)
    cur.execute("""
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = 'public'
        ORDER BY table_name;
    """)
    tables = [row[0] for row in cur.fetchall()]
    for t in tables:
        print(f"  {t}")

    for table in tables:
        print(f"\n{'=' * 70}")
        print(f"ТАБЛИЦА: {table}")
        print(f"{'=' * 70}")

        # Колонки, типы, nullable
        cur.execute("""
            SELECT column_name, data_type, is_nullable, column_default
            FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = %s
            ORDER BY ordinal_position;
        """, (table,))
        print("\nКолонки:")
        for col_name, data_type, is_nullable, default in cur.fetchall():
            null_marker = "NULL" if is_nullable == "YES" else "NOT NULL"
            default_marker = f" DEFAULT {default}" if default else ""
            print(f"  {col_name:30s} {data_type:20s} {null_marker}{default_marker}")

        # Первичный ключ
        cur.execute("""
            SELECT kcu.column_name
            FROM information_schema.table_constraints tc
            JOIN information_schema.key_column_usage kcu
              ON tc.constraint_name = kcu.constraint_name
            WHERE tc.table_schema = 'public' AND tc.table_name = %s
              AND tc.constraint_type = 'PRIMARY KEY';
        """, (table,))
        pk = [row[0] for row in cur.fetchall()]
        if pk:
            print(f"\nPrimary key: {', '.join(pk)}")

        # Внешние ключи
        cur.execute("""
            SELECT
                kcu.column_name,
                ccu.table_name AS foreign_table,
                ccu.column_name AS foreign_column
            FROM information_schema.table_constraints tc
            JOIN information_schema.key_column_usage kcu
              ON tc.constraint_name = kcu.constraint_name
            JOIN information_schema.constraint_column_usage ccu
              ON tc.constraint_name = ccu.constraint_name
            WHERE tc.table_schema = 'public' AND tc.table_name = %s
              AND tc.constraint_type = 'FOREIGN KEY';
        """, (table,))
        fks = cur.fetchall()
        if fks:
            print("\nForeign keys:")
            for col, ftable, fcol in fks:
                print(f"  {col} -> {ftable}.{fcol}")

        # Число строк
        cur.execute(f'SELECT COUNT(*) FROM "{table}";')
        count = cur.fetchone()[0]
        print(f"\nСтрок в таблице: {count}")

        # Несколько примеров
        if count > 0:
            cur.execute(f'SELECT * FROM "{table}" LIMIT 3;')
            col_names = [desc[0] for desc in cur.description]
            rows = cur.fetchall()
            print("\nПримеры строк (до 3):")
            for row in rows:
                print("  " + str(dict(zip(col_names, row))))

    cur.close()
    conn.close()



if __name__ == "__main__":
    main()