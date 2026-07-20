"""Реестр моделей галереи: витринные записи + обученные адаптеры.

Реестр объединяет два источника:

* **витрину** (:mod:`webapp.showcase`) — готовые результаты исследования с
  превью из ``assets/`` и параметрами из экспериментов;
* **обученные модели** — сохранённые пользователем адаптеры в рабочей
  директории (``webapp_data/gallery/<id>/``) с сайдкар-метаданными.

Импорт пресетов дёшев (без ``torch``), поэтому реестр работает в любом
окружении и наполняет интерфейс даже без GPU и базового чекпоинта.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

from stylegan_clip.presets import EXPERIMENTS, TrainingPreset

from .config import get_settings
from .showcase import SHOWCASE_MODELS

logger = logging.getLogger(__name__)

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(text: str) -> str:
    """Преобразует строку в безопасный идентификатор для файловой системы.

    Args:
        text: Исходная строка (например, название домена).

    Returns:
        Строка из латиницы, цифр и дефисов; пустой ввод даёт ``"model"``.
    """
    slug = _SLUG_RE.sub("-", text.strip().lower()).strip("-")
    return slug or "model"


def preset_chips(preset: dict[str, Any]) -> list[dict[str, str]]:
    """Собирает компактный набор «чипов» с ключевыми параметрами пресета.

    Args:
        preset: Словарь полей :class:`~stylegan_clip.presets.TrainingPreset`.

    Returns:
        Список пар ``{"label", "value"}`` для отображения в карточке.
    """
    clip_models = preset.get("clip_models") or ("ViT-B/32",)
    ranks = "{}/{}/{}/{}".format(
        preset.get("coarse_rank", "—"),
        preset.get("middle_rank", "—"),
        preset.get("fine_rank", "—"),
        preset.get("rgb_rank", "—"),
    )
    chips = [
        {"label": "Итерации", "value": str(preset.get("iterations", "—"))},
        {"label": "LoRA-ранги c/m/f/rgb", "value": ranks},
        {"label": "λ dir", "value": str(preset.get("lambda_dir", "—"))},
        {"label": "λ id", "value": str(preset.get("lambda_id", "—"))},
        {"label": "λ neg", "value": str(preset.get("lambda_neg", "—"))},
        {"label": "CLIP", "value": ", ".join(clip_models)},
    ]
    if preset.get("unfreeze_coarse"):
        chips.append({"label": "Режим", "value": "разморозка coarse"})
    return chips


def _showcase_infos() -> list[dict[str, Any]]:
    """Строит записи галереи из витринных моделей.

    Returns:
        Список словарей-описаний витринных моделей.
    """
    settings = get_settings()
    infos: list[dict[str, Any]] = []
    for item in SHOWCASE_MODELS:
        config = EXPERIMENTS[item.experiment]
        preset = asdict(config.preset)
        has_weights = bool(
            item.adapter and (settings.assets_dir / item.adapter).exists()
        )
        infos.append(
            {
                "id": item.model_id,
                "title": item.title,
                "domain": item.domain,
                "tagline": item.tagline,
                "target_prompt": config.target_prompt,
                "negative_prompt": config.negative_prompt,
                "preset": preset,
                "preset_chips": preset_chips(preset),
                "source": "showcase",
                "has_weights": has_weights,
                "demo": False,
                "created": None,
                "comment": config.comment,
            }
        )
    return infos


def _trained_infos() -> list[dict[str, Any]]:
    """Читает обученные модели из рабочей директории галереи.

    Returns:
        Список словарей-описаний обученных моделей, отсортированных по
        времени создания (свежие — первыми).
    """
    settings = get_settings()
    infos: list[dict[str, Any]] = []
    for meta_path in settings.gallery_dir.glob("*/meta.json"):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.warning("Пропущены повреждённые метаданные: %s", meta_path)
            continue
        meta.setdefault("preset_chips", preset_chips(meta.get("preset", {})))
        meta["has_weights"] = (meta_path.parent / "adapter.pt").exists()
        infos.append(meta)
    infos.sort(key=lambda m: m.get("created") or "", reverse=True)
    return infos


def list_models() -> list[dict[str, Any]]:
    """Возвращает все модели галереи: обученные сверху, затем витрина.

    Returns:
        Список описаний моделей для фронтенда.
    """
    return _trained_infos() + _showcase_infos()


def get_model(model_id: str) -> Optional[dict[str, Any]]:
    """Ищет модель по идентификатору.

    Args:
        model_id: Идентификатор модели.

    Returns:
        Описание модели или ``None``, если не найдена.
    """
    return next((m for m in list_models() if m["id"] == model_id), None)


def preview_path(model_id: str) -> Optional[Path]:
    """Возвращает путь к превью-изображению модели.

    Args:
        model_id: Идентификатор модели.

    Returns:
        Путь к файлу превью или ``None``.
    """
    settings = get_settings()
    trained = settings.gallery_dir / model_id / "preview.jpg"
    if trained.exists():
        return trained
    item = next((s for s in SHOWCASE_MODELS if s.model_id == model_id), None)
    if item is not None:
        asset = settings.assets_dir / item.asset
        return asset if asset.exists() else None
    return None


def weights_path(model_id: str) -> Optional[Path]:
    """Возвращает путь к чекпоинту адаптера модели.

    Ищет сначала среди обученных моделей галереи, затем — среди витринных
    записей с приложенным адаптером в ``assets/``.

    Args:
        model_id: Идентификатор модели.

    Returns:
        Путь к чекпоинту адаптера или ``None``, если весов нет.
    """
    settings = get_settings()
    trained = settings.gallery_dir / model_id / "adapter.pt"
    if trained.exists():
        return trained
    item = next((s for s in SHOWCASE_MODELS if s.model_id == model_id), None)
    if item is not None and item.adapter:
        asset = settings.assets_dir / item.adapter
        return asset if asset.exists() else None
    return None


def unique_model_id(title: str) -> str:
    """Генерирует свободный идентификатор модели на основе названия.

    Args:
        title: Пользовательское название модели.

    Returns:
        Уникальный (не занятый в галерее) идентификатор.
    """
    settings = get_settings()
    base = slugify(title)
    existing_ids = {s.model_id for s in SHOWCASE_MODELS}
    candidate = base
    suffix = 2
    while (settings.gallery_dir / candidate).exists() or candidate in existing_ids:
        candidate = f"{base}-{suffix}"
        suffix += 1
    return candidate


def register_trained(
    model_id: str,
    title: str,
    domain: str,
    target_prompt: str,
    negative_prompt: str,
    preset: TrainingPreset | dict[str, Any],
    created: str,
    seed: Optional[int],
    demo: bool,
) -> dict[str, Any]:
    """Создаёт запись обученной модели и её метаданные в галерее.

    Директория модели (``webapp_data/gallery/<id>/``) должна уже
    существовать и содержать ``preview.jpg`` (и, для не-демо, ``adapter.pt``).

    Args:
        model_id: Идентификатор модели (директория галереи).
        title: Отображаемое название.
        domain: Категория домена.
        target_prompt: Целевой промпт обучения.
        negative_prompt: Негативный промпт.
        preset: Пресет обучения (датакласс или словарь).
        created: Метка времени создания (ISO 8601).
        seed: Использованное зерно (или ``None``).
        demo: Признак демо-запуска (без реальных весов).

    Returns:
        Записанные метаданные модели.
    """
    settings = get_settings()
    preset_dict = asdict(preset) if isinstance(preset, TrainingPreset) else dict(preset)
    meta = {
        "id": model_id,
        "title": title,
        "domain": domain or "Пользовательский",
        "tagline": target_prompt[:120],
        "target_prompt": target_prompt,
        "negative_prompt": negative_prompt,
        "preset": preset_dict,
        "preset_chips": preset_chips(preset_dict),
        "source": "trained",
        "has_weights": (settings.gallery_dir / model_id / "adapter.pt").exists(),
        "demo": demo,
        "created": created,
        "seed": seed,
    }
    model_dir = settings.gallery_dir / model_id
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("Модель зарегистрирована в галерее: %s", model_id)
    return meta
