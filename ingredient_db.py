"""
Подключение к базе ингредиентов на Railway (схема catalog) — заменяет
ingredient_dictionary.json как источник данных для ingredient_matcher.py.

Почему не просто JOIN-запрос на каждое сопоставление, а загрузка в память:
1490 ингредиентов + 5911 алиасов — это не те объёмы, что требуют запроса
в БД на каждый токен состава (их были бы десятки на одно фото). Загружаем
весь каталог один раз при старте сервиса, матчинг остаётся в памяти —
ровно как сейчас с JSON-словарём, просто богаче по содержанию.

Что меняется по сравнению со старым ingredient_dictionary.json:
- Раньше: плоский список строк, одна строка = один ингредиент, без связи
  с чем-либо ещё.
- Теперь: список строк для сопоставления (канонические названия + ВСЕ их
  алиасы — больше шансов найти точное совпадение уже на этапе B0, не
  доходя до нечёткого сравнения), и отдельный словарь ALIAS_LOOKUP,
  который по найденной строке возвращает каноническое название, e_code,
  id ингредиента и категорию — это и есть обогащение результата, которого
  раньше физически не было (словарь не знал, что "Куркумины" и "E100" —
  один и тот же ингредиент).

ВАЖНО: catalog.ingredient_alias_review — это ОТДЕЛЬНАЯ таблица с
алиасами, ожидающими проверки (reason: ambiguous_name, e_code_mismatch и
т.п.). Сюда она намеренно НЕ подмешивается — если включить непроверенные
алиасы в основной матчинг, можно получить обратную версию бага с
E216/E211: два разных ингредиента окажутся "похожи" через сомнительный
алиас. Если понадобится использовать эту таблицу — то отдельным,
промаркированным путём, не наравне с проверенными алиасами.
"""

import os
from typing import Optional

import psycopg2
from db_connection import get_connection


def _get_connection(database_url: Optional[str] = None):
    return get_connection(database_url)


def load_ingredient_catalog(database_url: Optional[str] = None) -> tuple:
    """Загружает весь каталог ингредиентов + их проверенные алиасы.

    Возвращает (dictionary, alias_lookup):
      dictionary — плоский список нормализованных строк, ПОЛНОСТЬЮ
        совместимый по форме с тем, что раньше читалось из
        ingredient_dictionary.json. ingredient_matcher.match_composition()
        можно вызывать с ним без единого изменения в самом матчере.
      alias_lookup — dict: нормализованная строка -> {
          "ingredient_id": str (uuid),
          "canonical_name_ru": str,
          "e_code": str | None,
          "category": str | None,
      }
      Нужен, чтобы после сопоставления понять, какому РЕАЛЬНОМУ
      каноническому ингредиенту соответствует найденная строка (алиас это
      был или само каноническое название — по строке не отличить, а тут
      легко).
    """
    conn = _get_connection(database_url)
    cur = conn.cursor()

    dictionary = []
    alias_lookup = {}

    # Канонические названия — каждое само по себе тоже кандидат для
    # сопоставления (OCR может распознать именно его, а не алиас).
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

    # Проверенные алиасы (НЕ ingredient_alias_review — см. docstring).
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
        # При конфликте (один и тот же алиас у разных ингредиентов —
        # штатно не должно случаться при confidence=1.00, но на всякий
        # случай не падаем, просто оставляем первую встреченную версию
        # и не перезаписываем молча).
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
    """Полная замена hazard_detector.DANGEROUS_E_CODES данными из БД.

    Раньше (при первой проверке) regulatory_status='BANNED' стоял только у
    5 из 8 кодов (E121, E123, E128, E216, E217), и эта функция сознательно
    возвращала только их — merge_with_db_citations() ниже подстраховывала
    недостающие (E240, E924a, E924b) статическим списком. Теперь все 8
    добавлены в catalog.ingredient_rules — гибрид больше не нужен, грузим
    полностью отсюда.

    ВАЖНО (защита от тихой потери покрытия): если по какой-то причине в
    БД снова окажется меньше 8 кодов — это не "база стала строже", а,
    скорее всего, ошибка (кто-то случайно удалил/переименовал статус).
    Пустой результат — это не пустой список опасных веществ, а
    ПОЛНОСТЬЮ ОТКЛЮЧЁННЫЙ детектор опасных добавок, поэтому на пустом
    результате падаем с ошибкой, а не молча отдаём {}. На результате
    меньше 8 — громко предупреждаем, но не падаем (возможно, осознанно
    расширили критерии и это не баг).

    Формат возврата: e_code в нижнем регистре без пробелов -> каноническое
    название — тот же формат, что и DANGEROUS_E_CODES, для совместимости."""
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
    """То же самое, но с полными реквизитами источника — для отчёта и для
    поля citation в ответе сервиса (сейчас flagged_hazards его не отдаёт,
    это расширение на будущее, не обязательно подключать сразу).

    Ключ — тот же e_code в нижнем регистре, что и в load_banned_additives()."""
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
    """БОЛЬШЕ НЕ ИСПОЛЬЗУЕТСЯ в ocr_service.py (с тех пор как все 8 кодов
    появились в БД — см. load_banned_additives() выше). Оставлена в
    модуле на случай, если в будущем в DANGEROUS_E_CODES добавится новый
    код раньше, чем для него найдётся подтверждение в catalog.ingredient_rules
    — тогда снова понадобится не терять его при загрузке из БД.

    Аккуратно объединяет переданный статический список с тем, что
    подтвердилось в БД — не заменяет список целиком, только обновляет те
    ключи, для которых в БД реально нашлось BANNED-подтверждение, остальные
    остаются из статического списка без изменений.
    """
    db_confirmed = load_banned_additives(database_url)
    merged = dict(static_dangerous_codes)  # копия, не трогаем оригинал
    merged.update(db_confirmed)  # БД-данные приоритетнее там, где есть
    return merged


def resolve_canonical(matched_string: str, alias_lookup: dict) -> dict:
    """После im.match_composition() вернулась строка-кандидат (это мог
    быть и алиас, и само каноническое название — по строке не отличить).
    Эта функция возвращает запись из alias_lookup, чтобы отдать в ответе
    сервиса настоящее каноническое название, e_code и id, а не ту строку,
    которая случайно совпала с OCR-токеном.

    ОБНОВЛЕНИЕ: начиная с версии match_composition()/find_best_match() с
    параметром alias_lookup (ingredient_matcher.py), это разрешение
    делается АВТОМАТИЧЕСКИ внутри них — отдельно вызывать эту функцию в
    обычном потоке ocr_service.py больше не нужно. Оставлена как
    самостоятельная утилита на случай, если понадобится разрешить строку
    в каноническое имя где-то ещё, отдельно от match_composition().

    Возвращает alias_lookup[matched_string] либо пустую "заглушку", если
    почему-то не нашлось (не должно происходить, dictionary и alias_lookup
    строятся из одного и того же источника, но лучше не падать на
    проде)."""
    return alias_lookup.get(matched_string.strip().lower(), {
        "ingredient_id": None,
        "canonical_name_ru": matched_string,
        "e_code": None,
        "category": None,
    })
