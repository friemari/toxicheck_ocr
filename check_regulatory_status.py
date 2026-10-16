"""
Смотрим, какие значения вообще бывают у regulatory_status в
catalog.ingredient_rules — особенно интересует, есть ли там что-то про
запрет (не только PERMITTED_WITH_CONDITIONS, который уже видели в
примерах). Если найдётся статус вида FORBIDDEN/BANNED и т.п. — можно
будет строить список опасных кодов из реальных данных БД с подтверждённым
источником вместо захардкоженного списка.

Использование: та же переменная подключения.
    python3 check_regulatory_status.py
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

    print("=== Все значения regulatory_status и сколько строк на каждое ===")
    cur.execute("""
        SELECT regulatory_status, COUNT(*)
        FROM catalog.ingredient_rules
        GROUP BY regulatory_status
        ORDER BY COUNT(*) DESC;
    """)
    for status, count in cur.fetchall():
        print(f"  {status:40s} {count}")

    print("\n=== Наши 8 кодов (E121,E123,E128,E216,E217,E240,E924a,E924b) — есть ли они в catalog.ingredients? ===")
    our_codes = ["E121", "E123", "E128", "E216", "E217", "E240", "E924a", "E924b", "E924A", "E924B"]
    cur.execute("""
        SELECT i.e_code, i.canonical_name_ru, r.regulatory_status, r.citation, s.title, s.url
        FROM catalog.ingredients i
        LEFT JOIN catalog.ingredient_rules r ON r.ingredient_id = i.id
        LEFT JOIN catalog.regulatory_sources s ON s.id = r.source_id
        WHERE i.e_code = ANY(%s);
    """, (our_codes,))
    rows = cur.fetchall()
    if not rows:
        print("  Ни один из наших 8 кодов не нашёлся в catalog.ingredients вообще.")
    for e_code, name_ru, status, citation, source_title, source_url in rows:
        print(f"\n  {e_code} — {name_ru}")
        print(f"    regulatory_status: {status}")
        print(f"    citation: {citation}")
        print(f"    источник: {source_title} ({source_url})")

    print("\n=== Пример: сколько строк (ингредиентов) у строки с НЕСКОЛЬКИМИ алиасами ===")
    cur.execute("""
        SELECT i.canonical_name_ru, i.e_code, COUNT(a.id) as alias_count
        FROM catalog.ingredients i
        JOIN catalog.ingredient_aliases a ON a.ingredient_id = i.id
        GROUP BY i.id, i.canonical_name_ru, i.e_code
        ORDER BY alias_count DESC
        LIMIT 5;
    """)
    for name, e_code, cnt in cur.fetchall():
        print(f"  {name} ({e_code}): {cnt} алиасов")

    cur.close()
    conn.close()


if __name__ == "__main__":
    main()