"""Подключение к PostgreSQL через защищённый SSH-туннель ToxiCheck.

Пароль БД берётся из ``DATABASE_PASSWORD`` (предпочтительно),
``POSTGRES_PASSWORD`` или, для совместимости, из ``DATABASE_URL``. Сам URL
через сеть не используется: PostgreSQL всегда доступен только через туннель.
"""

import atexit
import os
from pathlib import Path
from typing import Optional
from urllib.parse import unquote, urlparse

import psycopg2
from dotenv import load_dotenv

# sshtunnel 0.4.0 ещё перечисляет DSA-ключи через paramiko.DSSKey, а в
# Paramiko 4 этот устаревший класс удалён. Подставляем заглушку только для
# перебора типов: DSA-ключи по-прежнему не принимаются, а RSA/ECDSA/Ed25519
# (включая ключ ToxiCheck) продолжают обрабатываться штатно.
import paramiko

if not hasattr(paramiko, "DSSKey"):
    class _UnsupportedDSSKey:
        @classmethod
        def from_private_key_file(cls, *args, **kwargs):
            raise paramiko.SSHException("DSA keys are not supported by this Paramiko version")

    paramiko.DSSKey = _UnsupportedDSSKey

from sshtunnel import SSHTunnelForwarder


# Локальный .env намеренно не попадает в Git (см. .gitignore). Загружаем
# абсолютным путём рядом с модулем, чтобы запуск из другой рабочей папки
# тоже использовал настройки этого проекта.
load_dotenv(Path(__file__).with_name(".env"))


SSH_HOST = "195.209.209.111"
SSH_USER = "db_tunnel"
DEFAULT_SSH_KEY = Path.home() / ".ssh" / "toxicheck-db"
# По умолчанию используем ~/.ssh/toxicheck-db; локальный .env может указать
# другое расположение приватного ключа, не копируя его в репозиторий.
SSH_KEY = Path(os.environ.get("TOXICHECK_SSH_KEY_PATH", str(DEFAULT_SSH_KEY))).expanduser()
SSH_HOST_KEY_LINE = (
    "ssh-ed25519 "
    "AAAAC3NzaC1lZDI1NTE5AAAAIDno/EqCYHYsT44dNuKFaUxeqQEZpLrI3s1OtN708ALH"
)


def _parsed_host_key() -> paramiko.PKey:
    """Превращает строку known_hosts в объект PKey, который понимает sshtunnel.

    sshtunnel 0.4.0 передаёт ssh_host_key как есть в Transport.connect(hostkey=...),
    а paramiko (начиная с 3.x) там ожидает объект PKey и зовёт hostkey.get_name() —
    на голой строке это падает с "'str' object has no attribute 'get_name'".
    HostKeyEntry.from_line() — штатный парсер строки формата known_hosts у paramiko,
    он уже возвращает нужный объект ключа (.key).
    """
    entry = paramiko.hostkeys.HostKeyEntry.from_line(f"{SSH_HOST} {SSH_HOST_KEY_LINE}")
    if entry is None or entry.key is None:
        raise RuntimeError(f"Не удалось распарсить SSH_HOST_KEY_LINE: {SSH_HOST_KEY_LINE!r}")
    return entry.key


SSH_HOST_KEY = _parsed_host_key()

DB_USER = os.environ.get("TOXICHECK_DB_USER", "toxicheck_editor")
DB_NAME = os.environ.get("TOXICHECK_DB_NAME", "toxicheck")
REMOTE_DB_HOST = os.environ.get("TOXICHECK_DB_REMOTE_HOST", "127.0.0.1")
REMOTE_DB_PORT = int(os.environ.get("TOXICHECK_DB_REMOTE_PORT", "15432"))

_tunnel: Optional[SSHTunnelForwarder] = None


def _database_password(database_url: Optional[str] = None) -> str:
    """Возвращает пароль, не выводя его в логи или тексты ошибок."""
    password = os.environ.get("DATABASE_PASSWORD") or os.environ.get("POSTGRES_PASSWORD")
    if password:
        return password

    url = database_url or os.environ.get("DATABASE_URL")
    if url:
        parsed = urlparse(url)
        if parsed.password:
            return unquote(parsed.password)

    raise RuntimeError(
        "Не задан пароль PostgreSQL. Задай DATABASE_PASSWORD (предпочтительно) "
        "или POSTGRES_PASSWORD. DATABASE_URL с паролем поддерживается для "
        "совместимости."
    )


def _get_tunnel() -> SSHTunnelForwarder:
    global _tunnel
    if _tunnel is not None and _tunnel.is_active:
        return _tunnel

    if not SSH_KEY.is_file():
        raise FileNotFoundError(
            f"SSH-ключ не найден: {SSH_KEY}. Помести приватный ключ по этому пути "
            "и выдай ему права 600 (chmod 600 <путь-к-ключу>)."
        )

    try:
        tunnel = SSHTunnelForwarder(
            ssh_address_or_host=(SSH_HOST, 22),
            ssh_username=SSH_USER,
            ssh_pkey=str(SSH_KEY),
            ssh_private_key_password=os.environ.get("SSH_KEY_PASSPHRASE") or None,
            ssh_host_key=SSH_HOST_KEY,
            ssh_config_file=None,
            allow_agent=False,
            remote_bind_address=(REMOTE_DB_HOST, REMOTE_DB_PORT),
            local_bind_address=("127.0.0.1", 0),
        )
        tunnel.start()
    except Exception as exc:
        raise RuntimeError(f"Не удалось установить SSH-туннель к БД: {exc}") from exc

    _tunnel = tunnel
    return tunnel


def get_connection(database_url: Optional[str] = None):
    """Открывает новое соединение PostgreSQL через общий SSH-туннель."""
    tunnel = _get_tunnel()
    try:
        return psycopg2.connect(
            host="127.0.0.1",
            port=tunnel.local_bind_port,
            dbname=DB_NAME,
            user=DB_USER,
            password=_database_password(database_url),
            connect_timeout=10,
        )
    except psycopg2.OperationalError as exc:
        raise RuntimeError(f"Не удалось подключиться к БД через SSH-туннель: {exc}") from exc


def close_tunnel() -> None:
    """Закрывает туннель; обычно вызывается автоматически при завершении процесса."""
    global _tunnel
    if _tunnel is not None:
        _tunnel.stop()
        _tunnel = None


atexit.register(close_tunnel)
