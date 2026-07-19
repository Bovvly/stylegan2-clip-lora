"""Загрузка и подготовка генератора StyleGAN2-FFHQ."""

from __future__ import annotations

import copy
import logging
from pathlib import Path

import torch

from .stylegan2 import Generator

logger = logging.getLogger(__name__)

DEFAULT_CKPT = "stylegan2-ffhq-config-f.pt"


def load_generator(
    device: torch.device,
    ckpt_path: str | Path = DEFAULT_CKPT,
    size: int = 1024,
    style_dim: int = 512,
    n_mlp: int = 8,
    channel_multiplier: int = 2,
) -> Generator:
    """Создаёт генератор StyleGAN2 и загружает в него EMA-веса.

    Args:
        device: Целевое устройство.
        ckpt_path: Путь к чекпоинту ``stylegan2-ffhq-config-f.pt``
            (ключ ``g_ema``).
        size: Разрешение выходной картинки (1024 для FFHQ config-f).
        style_dim: Размерность латентного пространства W.
        n_mlp: Число слоёв mapping-сети.
        channel_multiplier: Множитель ширины каналов синтез-сети.

    Returns:
        Генератор на указанном устройстве.

    Raises:
        FileNotFoundError: Если чекпоинт отсутствует.
    """
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Чекпоинт {ckpt_path} не найден. Скачайте его: "
            "https://huggingface.co/akhaliq/OneshotCLIP-stylegan2-ffhq/"
            "resolve/main/stylegan2-ffhq-config-f.pt"
        )

    generator = Generator(
        size=size, style_dim=style_dim, n_mlp=n_mlp, channel_multiplier=channel_multiplier
    )
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    generator.load_state_dict(checkpoint["g_ema"])
    logger.info("Генератор загружен из %s", ckpt_path)
    return generator.to(device)


def clone_frozen(generator: Generator) -> Generator:
    """Создаёт замороженную eval-копию генератора (референс G_frozen).

    Args:
        generator: Генератор-источник.

    Returns:
        Глубокая копия с ``requires_grad=False`` у всех параметров.
    """
    frozen = copy.deepcopy(generator).eval()
    for param in frozen.parameters():
        param.requires_grad = False
    return frozen
