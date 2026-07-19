"""CLIP-guided доменная адаптация StyleGAN2 через LoRA-адаптеры.

Символы пакета импортируются лениво (PEP 562): обращение к имени
подтягивает нужный подмодуль только в момент доступа. Благодаря этому
лёгкие модули (например, :mod:`stylegan_clip.presets`) можно использовать
без установленного ``torch`` — это важно для веб-сервиса в демо-режиме и
для быстрых импортов конфигураций.
"""

from __future__ import annotations

import importlib
from typing import Any

# Отображение публичного имени в подмодуль, где оно определено.
_EXPORTS: dict[str, str] = {
    "clone_frozen": "generator",
    "load_generator": "generator",
    "compare_generators": "inference",
    "LoRAParametrization": "lora",
    "build_optimizer": "lora",
    "get_lora_rank": "lora",
    "inject_lora": "lora",
    "load_adapter": "lora",
    "save_adapter": "lora",
    "CLIPDirectionLoss": "losses",
    "EXPERIMENTS": "presets",
    "STANDARD_PRESETS": "presets",
    "ExperimentConfig": "presets",
    "TrainingPreset": "presets",
    "set_seed": "training",
    "train_domain": "training",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Лениво импортирует публичный символ пакета по имени (PEP 562).

    Args:
        name: Имя запрашиваемого атрибута пакета.

    Returns:
        Запрошенный объект из соответствующего подмодуля.

    Raises:
        AttributeError: Если имя не входит в публичный API пакета.
    """
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(f".{module_name}", __name__)
    value = getattr(module, name)
    globals()[name] = value  # кэшируем, чтобы повторный доступ был мгновенным
    return value


def __dir__() -> list[str]:
    """Дополняет список атрибутов ленивыми экспортами для автодополнения."""
    return sorted(set(globals()) | set(_EXPORTS))
