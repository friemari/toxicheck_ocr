"""Загружает ингредиенты, проверенные алиасы и правила из каталога PostgreSQL."""

import os
from typing import Optional

import psycopg2
from db_connection import get_connection


def _get_connection(database_url: Optional[str] = None):
    return get_connection(database_url)


def load_ingredient_catalog(database_url: Optional[str] = None) -> tuple:
    """Загружает канонические названия и проверенные алиасы каталога."""
    conn = _get_connection(database_url)
    cur = conn.cursor()

    dictionary = []
    alias_lookup = {}


    cur.execute("""
        SELECT id, canonical_name_ru, e_code, category
        FROM catalog.ingredients
        WHERE is_active = true;
    """)
    for ingredient_id, canonical_name_ru, e_code, category in cur.fetchall():
        normalized = canonical_name_ru.strip().lower()
        if normalized and normalized not in alias_lookup:
            dictionary.append(normalized)
            alias_lookup[normalized] = {
                "ingredient_id": str(ingredient_id),
                "canonical_name_ru": canonical_name_ru,
                "e_code": e_code,
                "category": category,
            }


    cur.execute("""
        SELECT a.normalized_alias, i.id, i.canonical_name_ru, i.e_code, i.category
        FROM catalog.ingredient_aliases a
        JOIN catalog.ingredients i ON i.id = a.ingredient_id
        WHERE i.is_active = true;
    """)
    for normalized_alias, ingredient_id, canonical_name_ru, e_code, category in cur.fetchall():
        normalized = normalized_alias.strip().lower()
        if not normalized:
            continue
        if normalized not in alias_lookup:
            dictionary.append(normalized)


        alias_lookup.setdefault(normalized, {
            "ingredient_id": str(ingredient_id),
            "canonical_name_ru": canonical_name_ru,
            "e_code": e_code,
            "category": category,
        })

    cur.close()
    conn.close()

    return dictionary, alias_lookup


def load_banned_additives(database_url: Optional[str] = None) -> dict:
    """Загружает запрещённые добавки из базы данных."""
    conn = _get_connection(database_url)
    cur = conn.cursor()
    cur.execute("""
        SELECT i.e_code, i.canonical_name_ru
        FROM catalog.ingredient_rules r
        JOIN catalog.ingredients i ON i.id = r.ingredient_id
        WHERE r.regulatory_status = 'BANNED'
          AND i.e_code IS NOT NULL;
    """)
    result = {}
    for e_code, name in cur.fetchall():
        key = e_code.strip().lower().replace(" ", "")
        result[key] = name
    cur.close()
    conn.close()

    if not result:
        raise RuntimeError(
            "load_banned_additives() вернул 0 кодов — это отключает детектор "
            "опасных добавок целиком. Проверь regulatory_status в "
            "catalog.ingredient_rules (см. check_regulatory_status.py) — "
            "похоже на ошибку в данных, а не на пустую базу."
        )
    if len(result) < 8:
        print(
            f"ВНИМАНИЕ: load_banned_additives() вернул только {len(result)} "
            f"кодов, раньше было 8. Проверь check_regulatory_status.py перед "
            f"тем, как доверять этому списку в проде — возможно, что-то "
            f"пропало из БД."
        )

    return result


def load_banned_additive_citations(database_url: Optional[str] = None) -> dict:
    """Загружает источники для правил запрещённых добавок."""
    conn = _get_connection(database_url)
    cur = conn.cursor()
    cur.execute("""
        SELECT i.e_code, i.canonical_name_ru, r.citation, s.title, s.url
        FROM catalog.ingredient_rules r
        JOIN catalog.ingredients i ON i.id = r.ingredient_id
        LEFT JOIN catalog.regulatory_sources s ON s.id = r.source_id
        WHERE r.regulatory_status = 'BANNED'
          AND i.e_code IS NOT NULL;
    """)
    result = {}
    for e_code, name, citation, source_title, source_url in cur.fetchall():
        key = e_code.strip().lower().replace(" ", "")
        result[key] = {
            "name": name,
            "citation": citation,
            "source_title": source_title,
            "source_url": source_url,
        }
    cur.close()
    conn.close()
    return result


def merge_with_db_citations(static_dangerous_codes: dict, database_url: Optional[str] = None) -> dict:
    """Объединяет статические коды с записями и ссылками из каталога."""
    db_confirmed = load_banned_additives(database_url)
    merged = dict(static_dangerous_codes)  # копия, не трогаем оригинал
    merged.update(db_confirmed)  # БД-данные приоритетнее там, где есть
    return merged


def resolve_canonical(matched_string: str, alias_lookup: dict) -> dict:
    """Разрешает совпавшую строку в каноническую запись ингредиента."""
    return alias_lookup.get(matched_string.strip().lower(), {
        "ingredient_id": None,
        "canonical_name_ru": matched_string,
        "e_code": None,
        "category": None,
    })
