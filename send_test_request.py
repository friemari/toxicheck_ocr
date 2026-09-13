"""
Помощник для локального теста ocr_service.py — кодирует фото в base64,
отправляет на локальный сервис, печатает ответ.

Использование:
    python3 send_test_request.py path/to/photo.jpg
"""

import base64
import json
import sys

import requests

SERVICE_URL = "http://localhost:8000/recognize"


def main():
    if len(sys.argv) != 2:
        print("Использование: python3 send_test_request.py path/to/photo.jpg")
        return

    photo_path = sys.argv[1]

    with open(photo_path, "rb") as f:
        image_bytes = f.read()
    image_base64 = base64.b64encode(image_bytes).decode("utf-8")

    image_format = "png" if photo_path.lower().endswith(".png") else "jpeg"

    payload = {
        "request_id": "local-test-1",
        "image": image_base64,
        "image_format": image_format,
    }

    print(f"Отправляю {photo_path} ({len(image_bytes)} байт) на {SERVICE_URL}...")
    response = requests.post(SERVICE_URL, json=payload)

    print(f"\nHTTP статус: {response.status_code}")
    print(json.dumps(response.json(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()