"""
Фаза 3 — CV-препроцессинг для улучшения читаемости текста перед OCR.

Универсальный пайплайн (не завязан на конкретную категорию фото —
апскейл+резкость+контраст помогают и при мелком шрифте, и при лёгком
размытии, поэтому не делаем отдельную ветку "для мелкого текста").
"""

import cv2
import numpy as np

# Параметры пайплайна — вынесены наверх, чтобы было удобно тюнить и
# сравнивать разные комбинации на реальных данных.
UPSCALE_FACTOR = 2.0        # во сколько раз увеличиваем изображение
CLAHE_CLIP_LIMIT = 2.5      # ограничение контраста (выше = агрессивнее)
CLAHE_TILE_SIZE = (8, 8)    # размер тайлов для локального контраста
UNSHARP_AMOUNT = 1.5        # сила резкости (1.0 = нейтрально, >1 = резче)
UNSHARP_RADIUS = 3          # радиус размытия для маски резкости
DENOISE_STRENGTH = 5        # сила шумоподавления (0 = выключено)


def upscale(image: np.ndarray, factor: float = UPSCALE_FACTOR) -> np.ndarray:
    """Увеличивает изображение кубической интерполяцией — критично для
    мелкого шрифта, где штрихи букв физически слишком тонкие для OCR."""
    height, width = image.shape[:2]
    new_size = (int(width * factor), int(height * factor))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_CUBIC)


def enhance_contrast(gray: np.ndarray) -> np.ndarray:
    """CLAHE — локальный контраст, помогает и при засветах (glare), и при
    тусклом мелком шрифте, где буквы слабо отличаются от фона."""
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_SIZE)
    return clahe.apply(gray)


def unsharp_mask(gray: np.ndarray, amount: float = UNSHARP_AMOUNT, radius: int = UNSHARP_RADIUS) -> np.ndarray:
    """Классическая маска нерезкости: усиливает границы штрихов букв.
    После апскейла особенно полезна, т.к. интерполяция сама по себе
    немного размывает картинку."""
    blurred = cv2.GaussianBlur(gray, (0, 0), radius)
    sharpened = cv2.addWeighted(gray, 1 + amount, blurred, -amount, 0)
    return sharpened


def denoise(gray: np.ndarray, strength: int = DENOISE_STRENGTH) -> np.ndarray:
    """Лёгкое шумоподавление с сохранением границ — избыточная резкость
    выше может проявить шум подложки (например, гранитная столешница
    на фоне), это его чуть сглаживает без потери резкости текста."""
    if strength <= 0:
        return gray
    return cv2.fastNlMeansDenoising(gray, None, h=strength, templateWindowSize=7, searchWindowSize=21)


def enhance_image(image: np.ndarray) -> np.ndarray:
    """Полный пайплайн препроцессинга: апскейл -> ч/б -> шумоподавление ->
    контраст -> резкость. Порядок важен: шумоподавление до контраста
    (иначе CLAHE усилит шум), резкость — последним шагом."""
    upscaled = upscale(image)
    gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY) if len(upscaled.shape) == 3 else upscaled
    denoised = denoise(gray)
    contrasted = enhance_contrast(denoised)
    sharpened = unsharp_mask(contrasted)
    return sharpened


# --- Варианты пайплайна для абляционного теста (Фаза 3, шаг 2) ---
# Каждый вариант включает только часть шагов, чтобы понять, какой шаг
# реально помогает, а какой портит результат. Все работают от одного
# и того же входа (апскейл + ч/б), чтобы сравнение было честным.

def _to_gray_upscaled(image: np.ndarray) -> np.ndarray:
    upscaled = upscale(image)
    return cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY) if len(upscaled.shape) == 3 else upscaled


PIPELINE_VARIANTS = {
    "upscale_only": lambda image: _to_gray_upscaled(image),
    "upscale_clahe": lambda image: enhance_contrast(_to_gray_upscaled(image)),
    "upscale_sharpen": lambda image: unsharp_mask(_to_gray_upscaled(image)),
    "upscale_clahe_sharpen": lambda image: unsharp_mask(enhance_contrast(_to_gray_upscaled(image))),
    "upscale_denoise_clahe": lambda image: enhance_contrast(denoise(_to_gray_upscaled(image))),
    "full_pipeline": enhance_image,
}
