"""Конфигурация веб-сервиса: пути, переменные окружения, устройства.

Все настраиваемые значения читаются из переменных окружения с разумными
значениями по умолчанию, поэтому сервис запускается «из коробки» без
конфигурационных файлов, но легко переопределяется при развёртывании.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent


def _env_path(name: str, default: Path) -> Path:
    """Возвращает путь из переменной окружения либо значение по умолчанию.

    Args:
        name: Имя переменной окружения.
        default: Путь по умолчанию, если переменная не задана.

    Returns:
        Разрешённый абсолютный путь.
    """
    raw = os.environ.get(name)
    return Path(raw).expanduser().resolve() if raw else default


def _env_flag(name: str, default: bool = False) -> bool:
    """Читает булев флаг из переменной окружения.

    Args:
        name: Имя переменной окружения.
        default: Значение по умолчанию.

    Returns:
        ``True`` для значений ``1/true/yes/on`` (без учёта регистра).
    """
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    """Собранные настройки сервиса.

    Attributes:
        project_root: Корень репозитория.
        static_dir: Директория со статикой фронтенда.
        assets_dir: Директория с витринными изображениями (``assets/``).
        data_dir: Рабочая директория сервиса (галерея, превью обучения,
            загрузки). Хранится вне репозитория по умолчанию.
        gallery_dir: Директория обученных/сохранённых моделей галереи.
        uploads_dir: Директория временных пользовательских загрузок.
        base_ckpt: Путь к базовому чекпоинту StyleGAN2-FFHQ.
        force_demo: Принудительный демо-режим (симуляция вместо реального
            инференса/обучения) даже при наличии GPU и чекпоинта.
        max_upload_mb: Ограничение размера пользовательской загрузки, МБ.
    """

    project_root: Path
    static_dir: Path
    assets_dir: Path
    data_dir: Path
    gallery_dir: Path
    uploads_dir: Path
    base_ckpt: Path
    force_demo: bool
    max_upload_mb: int


@lru_cache
def get_settings() -> Settings:
    """Собирает и кэширует настройки сервиса.

    Returns:
        Экземпляр :class:`Settings`. Директории данных создаются при
        первом обращении.
    """
    data_dir = _env_path("STYLEGAN_CLIP_DATA", PROJECT_ROOT / "webapp_data")
    gallery_dir = data_dir / "gallery"
    uploads_dir = data_dir / "uploads"
    base_ckpt = _env_path(
        "STYLEGAN_CLIP_CKPT", PROJECT_ROOT / "stylegan2-ffhq-config-f.pt"
    )

    for directory in (data_dir, gallery_dir, uploads_dir):
        directory.mkdir(parents=True, exist_ok=True)

    return Settings(
        project_root=PROJECT_ROOT,
        static_dir=PACKAGE_DIR / "static",
        assets_dir=PROJECT_ROOT / "assets",
        data_dir=data_dir,
        gallery_dir=gallery_dir,
        uploads_dir=uploads_dir,
        base_ckpt=base_ckpt,
        force_demo=_env_flag("STYLEGAN_CLIP_DEMO", default=False),
        max_upload_mb=int(os.environ.get("STYLEGAN_CLIP_MAX_UPLOAD_MB", "16")),
    )
