"""
Разовая миграция: создаёт схему decision_tree и две таблицы — замену
review_queue.json и training_data.jsonl. Отдельная схема от catalog
(данные разного назначения: catalog — справочник ингредиентов от
Морозова, decision_tree — наши внутренние данные для будущего
переобучения дерева решений).

Идемпотентно (CREATE ... IF NOT EXISTS) — можно запускать повторно,
ничего не сломает и не затрёт существующие данные.

Использование:
    export DATABASE_URL="postgresql://postgres:<пароль>@trolley.proxy.rlwy.net:<порт>/railway"
    python3 migrate_decision_tree_schema.py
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

DDL = """
CREATE SCHEMA IF NOT EXISTS decision_tree;

CREATE TABLE IF NOT EXISTS decision_tree.review_queue (
    review_id               uuid PRIMARY KEY,
    request_id              text NOT NULL,
    token_raw                text NOT NULL,
    candidate_canonical_name text NOT NULL,
    match_score              numeric(5,4) NOT NULL,
    was_accepted             boolean NOT NULL,
    is_hazard                boolean NOT NULL DEFAULT false,
    status                   text NOT NULL DEFAULT 'pending',
    label                    text,
    corrected_canonical_name text,
    created_at               timestamptz NOT NULL DEFAULT now(),
    labeled_at                timestamptz
);

CREATE INDEX IF NOT EXISTS idx_review_queue_pending
    ON decision_tree.review_queue (status, is_hazard DESC, created_at ASC);

CREATE TABLE IF NOT EXISTS decision_tree.training_data (
    id              bigserial PRIMARY KEY,
    token_raw       text NOT NULL,
    canonical_name  text NOT NULL,
    label           smallint NOT NULL,  -- 1 = верное сопоставление, 0 = неверное
    source          text NOT NULL,      -- 'review' | 'manual_correction'
    created_at      timestamptz NOT NULL DEFAULT now()
);
"""


def main():
    conn = psycopg2.connect(DATABASE_URL)
    cur = conn.cursor()
    cur.execute(DDL)
    conn.commit()

    cur.execute("""
        SELECT table_name FROM information_schema.tables
        WHERE table_schema = 'decision_tree' ORDER BY table_name;
    """)
    print("Таблицы в схеме decision_tree:")
    for (table_name,) in cur.fetchall():
        print(f"  {table_name}")

    cur.close()
    conn.close()
    print("\nГотово.")


if __name__ == "__main__":
    main()