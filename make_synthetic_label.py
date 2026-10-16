"""
Генерирует синтетическое "фото" этикетки с текстом состава — нужно для
сквозной проверки hazard_detector.py через весь пайплайн (фото -> OCR ->
детектор), потому что реальных продуктов с этими добавками в магазине не
найти (они в основном запрещены/сняты с производства).

Использование:
    python3 make_synthetic_label.py
    python3 send_test_request.py synthetic_label_e216.jpg
Ожидаемо в ответе: flagged_hazards содержит Е216 (Пропилпарабен, certainty=high).
"""

from PIL import Image, ImageDraw, ImageFont

TEXT = (
    "Состав: вода питьевая, сахар, консервант Е216, "
    "регулятор кислотности лимонная кислота, ароматизатор натуральный"
)

# Кандидаты шрифтов на разных ОС — DejaVuSans почти никогда не стоит на
# macOS "из коробки" (это линуксовый шрифт), из-за чего PIL тихо
# откатывался на ImageFont.load_default() — крошечный нечитаемый для OCR
# битмап-шрифт без сглаживания. Отсюда был мусор в OCR ("оооооо...").
FONT_CANDIDATES = [
    "DejaVuSans.ttf",                                   # Linux (часто есть)
    "/System/Library/Fonts/Helvetica.ttc",              # macOS
    "/System/Library/Fonts/Supplemental/Arial.ttf",     # macOS
    "/Library/Fonts/Arial.ttf",                         # macOS (старые версии)
    "Arial.ttf",                                        # Windows
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",  # Linux (полный путь)
]

FONT_SIZE = 40


def _load_font() -> ImageFont.FreeTypeFont:
    for candidate in FONT_CANDIDATES:
        try:
            font = ImageFont.truetype(candidate, FONT_SIZE)
            print(f"Шрифт найден: {candidate}")
            return font
        except OSError:
            continue
    raise RuntimeError(
        "Не нашла ни одного масштабируемого шрифта из списка FONT_CANDIDATES. "
        "Без него PIL откатится на нечитаемый для OCR битмап-шрифт по умолчанию — "
        "добавь путь к любому .ttf/.ttc, который реально есть на твоей машине "
        "(поищи: find /System/Library/Fonts -name '*.ttc' в терминале на macOS)."
    )


def make_label(text: str, output_path: str) -> None:
    font = _load_font()  # падаем с понятной ошибкой, а не тихо остаёмся с мусором

    width = 1400
    draw_dummy = ImageDraw.Draw(Image.new("RGB", (1, 1)))

    words = text.split()
    lines, current_line = [], ""
    for word in words:
        trial = (current_line + " " + word).strip()
        if draw_dummy.textlength(trial, font=font) > width - 80:
            lines.append(current_line)
            current_line = word
        else:
            current_line = trial
    if current_line:
        lines.append(current_line)

    line_height = int(FONT_SIZE * 1.5)
    height = line_height * len(lines) + 80

    image = Image.new("RGB", (width, height), color="white")
    draw = ImageDraw.Draw(image)

    y = 40
    for line in lines:
        draw.text((40, y), line, fill="black", font=font)
        y += line_height

    image.save(output_path, quality=95)
    print(f"Сохранено: {output_path} ({width}x{height})")


if __name__ == "__main__":
    make_label(TEXT, "synthetic_label_e216.jpg")