"""Хранит очередь ручной проверки и размеченные исправления в PostgreSQL."""

import os
import uuid
from typing import Optional

import psycopg2
from db_connection import get_connection


def _get_connection(database_url: Optional[str] = None):
    return get_connection(database_url)


def _insert_training_example(cur, token_raw: str, canonical_name: str, label: int, source: str) -> None:
    cur.execute("""
        INSERT INTO decision_tree.training_data (token_raw, canonical_name, label, source)
        VALUES (%s, %s, %s, %s);
    """, (token_raw, canonical_name, label, source))


def add_review_candidates(request_id: str, review_candidates: list, is_hazard: bool = False) -> list:
    """Добавляет сомнительные совпадения в очередь ручной проверки."""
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
    """Сохраняет вердикт по элементу очереди и обучающую метку."""
    conn = _get_connection()
    cur = conn.cursor()

    cur.execute("""
        SELECT token_raw, candidate_canonical_name, is_hazard
        FROM decision_tree.review_queue
        WHERE review_id = %s AND status = 'pending';
    """, (review_id,))
    row = cur.fetchone()
    if row is None:
        cur.close()
        conn.close()
        return None

    token_raw, candidate_canonical_name, is_hazard = row
    label = "correct" if is_correct else "incorrect"

    cur.execute("""
        UPDATE decision_tree.review_queue
        SET status = 'labeled', label = %s, corrected_canonical_name = %s, labeled_at = now()
        WHERE review_id = %s;
    """, (label, corrected_canonical_name, review_id))

    if not is_hazard:
        _insert_training_example(
            cur, token_raw, candidate_canonical_name, int(is_correct), "review"
        )
        if not is_correct and corrected_canonical_name:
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


def add_manual_correction(request_id: str, token_raw: str, corrected_canonical_name: str) -> None:
    """Сохраняет ручное исправление как обучающий пример."""
    conn = _get_connection()
    cur = conn.cursor()
    _insert_training_example(cur, token_raw, corrected_canonical_name, 1, "manual_correction")
    conn.commit()
    cur.close()
    conn.close()
