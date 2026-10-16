# Контракт OCR/CV Service ↔ Backend (v0.2 — актуализировано под реальную реализацию)

Формат: JSON. Транспорт (REST/HTTP или очередь) — уточнить с Морозовым отдельно,
здесь фиксируется только структура данных.

**Что изменилось с v0.1:** в исходном плане предполагалось обученное дерево
решений (`match_method: decision_tree_correction`) для сопоставления
ингредиентов. По факту эвристический матчер (без ML) на реальных фото
обошёл обученное дерево — дерево переобучилось на синтетическом шуме,
который не отражал реальные ошибки Tesseract. Подробности — в
`ingredient_matcher.py`. Поэтому:
- поле `match_method` убрано (сейчас единственный метод — эвристика)
- `canonical_id` убран — у нас пока нет полноценной базы ингредиентов с ID
  (это Фаза 5), словарь — плоский список канонических названий
- статус `partial` заменён на явный `needs_retake` (см. ниже, это другая
  по смыслу вещь: не "частично распознано", а "фото настолько плохое, что
  результату нельзя доверять вообще")

## Запрос: Backend → OCR/CV Service

Backend вызывает сервис, когда товар не найден по штрихкоду и нужен fallback-сценарий.

```json
{
  "request_id": "b3f1c2e0-4b2a-4a7a-9c3d-1a2b3c4d5e6f",
  "image": "<base64-encoded JPEG/PNG>",
  "image_format": "jpeg",
  "locale": "ru",
  "context": {
    "product_id": null,
    "source": "camera_scan"
  }
}
```

| Поле | Тип | Обязательное | Описание |
|---|---|---|---|
| `request_id` | string (uuid) | да | Для трассировки запроса между сервисами |
| `image` | string (base64) | да | Фото состава |
| `image_format` | string | да | `jpeg` \| `png` |
| `locale` | string | да | Язык состава, на MVP всегда `ru` |
| `context.product_id` | string \| null | нет | Если товар частично идентифицирован (например, по названию), но состав нужно перепроверить фото |
| `context.source` | string | нет | Откуда пришёл запрос — для аналитики/логов |

## Ответ: OCR/CV Service → Backend

### Успешное распознавание (`status: "success"`)

```json
{
  "request_id": "b3f1c2e0-4b2a-4a7a-9c3d-1a2b3c4d5e6f",
  "status": "success",
  "processing_time_ms": 850,
  "ocr": {
    "raw_text": "Состав: сахар, мука пшеничная, консервант е211, ...",
    "ocr_confidence": 0.87
  },
  "extracted_composition": "сахар, мука пшеничная, консервант е211",
  "extracted_allergens": "",
  "ingredients": [
    {
      "token_raw": "сахар",
      "canonical_name": "сахар",
      "match_score": 1.0,
      "is_e_code": false
    },
    {
      "token_raw": "консервант е211",
      "canonical_name": "е211",
      "match_score": 1.0,
      "is_e_code": true
    }
  ],
  "unmatched_tokens": ["ыраматизатор идентичный натуральному"],
  "queued_for_review": 1,
  "error": null
}
```

### Фото нечитаемо, нужна пересъёмка (`status: "needs_retake"`)

Раньше такой случай не был предусмотрен отдельно (все плохие фото либо
давали `success` с мусорным результатом, либо `error`). Теперь — явный
статус: OCR отработал, но confidence ниже порога (0.45), результату
доверять нельзя, backend должен попросить пользователя переснять.

```json
{
  "request_id": "b3f1c2e0-4b2a-4a7a-9c3d-1a2b3c4d5e6f",
  "status": "needs_retake",
  "processing_time_ms": 620,
  "ocr": {
    "raw_text": "<мусорный текст, для отладки/логов>",
    "ocr_confidence": 0.31
  },
  "extracted_composition": null,
  "extracted_allergens": null,
  "ingredients": null,
  "unmatched_tokens": null,
  "queued_for_review": 0,
  "retake_reason": "Низкая уверенность распознавания (0.31 < 0.45). Попросите пользователя переснять фото при лучшем освещении, ближе к тексту состава.",
  "error": null
}
```

### Ошибка (`status: "error"`)

```json
{
  "request_id": "b3f1c2e0-4b2a-4a7a-9c3d-1a2b3c4d5e6f",
  "status": "error",
  "processing_time_ms": 120,
  "ocr": null,
  "extracted_composition": null,
  "extracted_allergens": null,
  "ingredients": null,
  "unmatched_tokens": null,
  "queued_for_review": 0,
  "error": {
    "code": "IMAGE_UNREADABLE",
    "message": "Не удалось декодировать изображение"
  }
}
```

### Описание полей ответа

| Поле | Тип | Описание |
|---|---|---|
| `status` | enum | `success` \| `needs_retake` \| `error` |
| `processing_time_ms` | int | Для контроля SLA (цель: ≤ 10 сек на весь OCR-сценарий) |
| `ocr.raw_text` | string | Сырой текст после OCR, до нормализации — нужен для отладки |
| `ocr.ocr_confidence` | float 0–1 | Средняя уверенность Tesseract; ниже 0.45 → `needs_retake` |
| `ingredients[].match_score` | float 0–1 | Оценка похожести токена и канонического названия (эвристика: Левенштейн + Дамерау-Левенштейн + биграммы + длина) |
| `ingredients[].is_e_code` | bool | Признак, что это E-код |
| `unmatched_tokens` | array[string] | Токены без совпадения в словаре — кандидаты на расширение словаря |
| `queued_for_review` | int | Сколько токенов из этого запроса ушло во внутреннюю очередь на ручную проверку (см. ниже) — backend может это игнорировать, чисто для мониторинга |
| `retake_reason` | string \| null | Только при `needs_retake` — человекочитаемая причина для UI |
| `error.code` | enum | `IMAGE_UNREADABLE` \| `TIMEOUT` \| `INTERNAL_ERROR` |

## Внутренние эндпоинты — активное обучение (не для интеграции с продом,
для нашей команды/QA)

Появились три служебных эндпоинта — backend их не вызывает, они нужны нам
для накопления реальных обучающих данных (см. `review_store.py`):

- `GET /review/pending?limit=20` — токены, где эвристика сама не уверена (match_score в середине диапазона), на ручную разметку да/нет
- `POST /review/label` — `{review_id, is_correct, corrected_canonical_name?}`
- `POST /correct` — `{request_id, token_raw, corrected_canonical_name}` — прямая правка, например если решим прокинуть её из приложения при правках пользователя

## Открытые вопросы к согласованию с Морозовым

1. Транспорт: синхронный REST-вызов или через очередь (если OCR может быть медленным на слабых устройствах)?
2. Кто отвечает за retry-логику при `status: "error"` — сервис или Backend?
3. Как backend должен реагировать на `status: "needs_retake"` — это новый статус, нужно решить UX (показать сообщение и кнопку "переснять" сразу, или ретраить автоматически один раз?)
4. Нужно ли отдавать bounding box/координаты токена на фото (для UI-подсветки после MVP)? Пока не отдаём.
5. `unmatched_tokens` — если их накопится много на реальном трафике, имеет смысл добавить endpoint, которым backend сможет их пакетно выгружать для расширения словаря (сейчас это видно только через наши внутренние файлы).