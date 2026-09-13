# Контракт OCR/CV Service ↔ Backend (v0.1, черновик Фазы 0)

Формат: JSON. Транспорт (REST/HTTP или очередь) — уточнить с Морозовым отдельно,
здесь фиксируется только структура данных.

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

```json
{
  "request_id": "b3f1c2e0-4b2a-4a7a-9c3d-1a2b3c4d5e6f",
  "status": "success",
  "processing_time_ms": 850,
  "ocr": {
    "raw_text": "сахар, мука пшеничная, консервант е211, ароматизатор идентичный натуральному",
    "ocr_confidence": 0.87
  },
  "ingredients": [
    {
      "position": 0,
      "token_raw": "сахар",
      "canonical_id": "ing_0001",
      "canonical_name": "Сахар",
      "match_method": "ocr_direct",
      "confidence": 0.98,
      "is_e_code": false
    },
    {
      "position": 2,
      "token_raw": "консервант е211",
      "canonical_id": "e211",
      "canonical_name": "Бензоат натрия",
      "match_method": "decision_tree_correction",
      "confidence": 0.91,
      "is_e_code": true
    }
  ],
  "unmatched_tokens": [
    {
      "token_raw": "ыраматизатор идентичный натуральному",
      "reason": "low_confidence_below_threshold"
    }
  ],
  "error": null
}
```

```json
{
  "request_id": "b3f1c2e0-4b2a-4a7a-9c3d-1a2b3c4d5e6f",
  "status": "error",
  "processing_time_ms": 120,
  "ocr": null,
  "ingredients": [],
  "unmatched_tokens": [],
  "error": {
    "code": "IMAGE_UNREADABLE",
    "message": "Не удалось распознать текст на изображении"
  }
}
```

### Описание полей ответа

| Поле | Тип | Описание |
|---|---|---|
| `status` | enum | `success` \| `partial` (есть unmatched_tokens) \| `error` |
| `processing_time_ms` | int | Для контроля SLA (цель: ≤ 10 сек на весь OCR-сценарий, см. чек-лист) |
| `ocr.raw_text` | string | Сырой текст после OCR, до нормализации — нужен для отладки и дообучения |
| `ocr.ocr_confidence` | float 0–1 | Средняя уверенность Tesseract по строке |
| `ingredients[].match_method` | enum | `ocr_direct` (сразу нашёлся в справочнике) \| `decision_tree_correction` (исправлен деревом решений) \| `unmatched` |
| `ingredients[].is_e_code` | bool | Признак, что это E-код — понадобится Rule Engine для приоритизации |
| `unmatched_tokens` | array | Токены, которые не удалось сопоставить ни напрямую, ни через дерево решений — уходят в очередь на ручную модерацию/пополнение словаря |
| `error.code` | enum | `IMAGE_UNREADABLE` \| `TIMEOUT` \| `INTERNAL_ERROR` — список расширяется по мере интеграции |

## Открытые вопросы к согласованию с Морозовым

1. Транспорт: синхронный REST-вызов или через очередь (если OCR может быть медленным на слабых устройствах)?
2. Кто отвечает за retry-логику при `status: error` — сервис или Backend?
3. Нужно ли отдавать bounding box/координаты токена на фото (для UI-подсветки на этапе после MVP)? На MVP предлагаю не отдавать — не в требованиях БФТ.
4. Порог `confidence`, ниже которого токен уходит в `unmatched_tokens` — фиксируем как конфигурируемый параметр (не хардкодить), чтобы тюнить после Фазы 4.
