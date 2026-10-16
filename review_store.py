"""
Хранилище для активного обучения (Фаза 4) — теперь в БД (схема
decision_tree на той же Railway Postgres, что и catalog ингредиентов), а
не в локальных файлах review_queue.json / training_data.jsonl.

Почему это было важно перенести именно сейчас: review_store.py сам же
предупреждал в своём докстринге, что хранение на диске контейнера не
переживёт рестарт/редеплой без persistent volume. Раз подключение к
Postgres уже поднято ради ingredient_db.py, перенос стал дёшев — не нужно
было заводить отдельную инфраструктуру с нуля.

Схема отдельная от catalog (decision_tree, не catalog) — данные разного
назначения: catalog — справочник от Морозова, decision_tree — наши
внутренние данные для будущего переобучения дерева решений (Фаза 4).
Перед первым использованием нужно один раз прогнать
migrate_decision_tree_schema.py, чтобы создать таблицы.

Два потока данных — то же самое, что и раньше, просто в таблицах, а не в
файлах:
  1. decision_tree.review_queue — очередь токенов в "зоне неуверенности"
     эвристики, которые нужно посмотреть глазами и сказать да/нет.
  2. decision_tree.training_data — готовые пары (токен, канонический
     ингредиент, метка) после разметки — будущая обучающая выборка для
     настоящего дерева решений.

Интерфейс (имена функций и форма возвращаемых данных) НЕ изменился по
сравнению со старой файловой версией — ocr_service.py вызывает эти
функции без единой правки на своей стороне.
"""

import os
import uuid
from typing import Optional

import psycopg2


def _get_connection(database_url: Optional[str] = None):
    url = database_url or os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError(
            "Нет строки подключения к БД. Задай переменную окружения "
            "DATABASE_URL (та же, что использует ingredient_db.py)."
        )
    return psycopg2.connect(url)


def _insert_training_example(cur, token_raw: str, canonical_name: str, label: int, source: str) -> None:
    cur.execute("""
        INSERT INTO decision_tree.training_data (token_raw, canonical_name, label, source)
        VALUES (%s, %s, %s, %s);
    """, (token_raw, canonical_name, label, source))


# ---------------------------------------------------------------------
# Очередь на ревью (активное обучение)
# ---------------------------------------------------------------------

def add_review_candidates(request_id: str, review_candidates: list, is_hazard: bool = False) -> list:
    """Кладёт в очередь токены из "зоны неуверенности" одного запроса.
    is_hazard=True — для находок hazard_detector.py (needs_verification по
    опасным E-кодам): такие записи идут первыми в get_pending_reviews.
    Возвращает список присвоенных review_id (для трассировки в ответе)."""
    if not review_candidates:
        return []

    conn = _get_connection()
    cur = conn.cursor()
    review_ids = []
    for candidate in review_candidates:
        review_id = str(uuid.uuid4())
        cur.execute("""
            INSERT INTO decision_tree.review_queue
                (review_id, request_id, token_raw, candidate_canonical_name,
                 match_score, was_accepted, is_hazard, status)
            VALUES (%s, %s, %s, %s, %s, %s, %s, 'pending');
        """, (
            review_id, request_id, candidate["token_raw"],
            candidate["candidate_canonical_name"], candidate["match_score"],
            candidate["was_accepted"], is_hazard,
        ))
        review_ids.append(review_id)
    conn.commit()
    cur.close()
    conn.close()
    return review_ids


def get_pending_reviews(limit: int = 20) -> list:
    """Приоритет — сначала потенциально опасные находки (is_hazard=True),
    потом всё остальное по времени поступления — та же сортировка, что
    была в файловой версии, теперь через ORDER BY вместо Python sort."""
    conn = _get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT review_id, request_id, token_raw, candidate_canonical_name,
               match_score, was_accepted, is_hazard
        FROM decision_tree.review_queue
        WHERE status = 'pending'
        ORDER BY is_hazard DESC, created_at ASC
        LIMIT %s;
    """, (limit,))
    rows = cur.fetchall()
    cur.close()
    conn.close()

    return [
        {
            "review_id": str(review_id),
            "request_id": request_id,
            "token_raw": token_raw,
            "candidate_canonical_name": candidate_canonical_name,
            "match_score": float(match_score),
            "was_accepted": was_accepted,
            "is_hazard": is_hazard,
        }
        for review_id, request_id, token_raw, candidate_canonical_name, match_score, was_accepted, is_hazard in rows
    ]


def count_pending_reviews() -> int:
    conn = _get_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM decision_tree.review_queue WHERE status = 'pending';")
    count = cur.fetchone()[0]
    cur.close()
    conn.close()
    return count


def label_review(review_id: str, is_correct: bool, corrected_canonical_name: Optional[str] = None) -> Optional[dict]:
    """Записывает вердикт по одному элементу очереди и сразу превращает
    его в обучающий пример (decision_tree.training_data). Возвращает
    обновлённую запись, либо None, если review_id не найден или уже
    размечен (та же логика, что и в файловой версии — WHERE status='pending'
    не даёт разметить дважды)."""
    conn = _get_connection()
    cur = conn.cursor()

    cur.execute("""
        SELECT token_raw, candidate_canonical_name
        FROM decision_tree.review_queue
        WHERE review_id = %s AND status = 'pending';
    """, (review_id,))
    row = cur.fetchone()
    if row is None:
        cur.close()
        conn.close()
        return None

    token_raw, candidate_canonical_name = row
    label = "correct" if is_correct else "incorrect"

    cur.execute("""
        UPDATE decision_tree.review_queue
        SET status = 'labeled', label = %s, corrected_canonical_name = %s, labeled_at = now()
        WHERE review_id = %s;
    """, (label, corrected_canonical_name, review_id))

    if is_correct:
        _insert_training_example(cur, token_raw, candidate_canonical_name, 1, "review")
    else:
        # исходное сопоставление было неверным — негативный пример
        _insert_training_example(cur, token_raw, candidate_canonical_name, 0, "review")
        # если разметчик указал правильный вариант — ценный позитивный пример
        if corrected_canonical_name:
            _insert_training_example(cur, token_raw, corrected_canonical_name, 1, "review")

    conn.commit()
    cur.close()
    conn.close()

    return {
        "review_id": review_id,
        "token_raw": token_raw,
        "candidate_canonical_name": candidate_canonical_name,
        "status": "labeled",
        "label": label,
        "corrected_canonical_name": corrected_canonical_name,
    }


# ---------------------------------------------------------------------
# Ручная коррекция (например, из приложения — пользователь поправил
# ингредиент, который распознался неправильно или не распознался вовсе)
# ---------------------------------------------------------------------

def add_manual_correction(request_id: str, token_raw: str, corrected_canonical_name: str) -> None:
    """Прямая правка в обход очереди на ревью — сразу даёт позитивный
    обучающий пример. source='manual_correction' отдельно от source='review',
    чтобы при обучении можно было взвесить их иначе — правки живых
    пользователей обычно ценнее случайной внутренней проверки."""
    conn = _get_connection()
    cur = conn.cursor()
    _insert_training_example(cur, token_raw, corrected_canonical_name, 1, "manual_correction")
    conn.commit()
    cur.close()
    conn.close()