"""Инференс: генерация сравнений «оригинал vs адаптированный домен»."""

from __future__ import annotations

from typing import Optional

import torch
from torchvision.utils import make_grid

from .masks import composite_foreground, foreground_mask, foreground_mask_from_preset
from .presets import TrainingPreset
from .stylegan2 import Generator


@torch.no_grad()
def compare_generators(
    gen_frozen: Generator,
    gen_adapted: Generator,
    batch_size: int = 3,
    seed: int = 42,
    truncation: float = 0.7,
    device: Optional[torch.device] = None,
    composite_background: bool = True,
    background: str = "keep",
    preset: Optional[TrainingPreset] = None,
) -> torch.Tensor:
    """Строит сетку сравнения двух генераторов на одинаковых латентах.

    В каждой строке сетки слева — лицо замороженного генератора,
    справа — то же лицо после доменной адаптации.

    Args:
        gen_frozen: Исходный генератор FFHQ.
        gen_adapted: Генератор с загруженным адаптером.
        batch_size: Число сравниваемых лиц (строк сетки).
        seed: Зерно генерации латентов; смена зерна даёт новые лица.
        truncation: Коэффициент truncation trick (меньше — стабильнее
            и ближе к «среднему» лицу).
        device: Устройство генерации; по умолчанию — устройство модели.
        composite_background: Заменять фон адаптированной картинки чистым
            фоном замороженного генератора по маске лица. Убирает «взлом»
            фона CLIP-адаптером на корню (артефакты адаптера в фон не
            попадают). Для лицевых доменов — рекомендуемый режим.
        background: Режим фона при композите: ``"keep"`` (чистое боке
            оригинала), ``"blur"`` (доп. размытие) или ``"flatten"``
            (плоский средний цвет). См. ``masks.composite_foreground``.
        preset: Пресет адаптера — берётся геометрия маски (``mask_*``).
            None — маска с дефолтной геометрией FFHQ.

    Returns:
        Тензор сетки ``(3, H, W)`` в диапазоне [0, 1].
    """
    device = device or next(gen_frozen.parameters()).device
    gen_frozen.eval()
    gen_adapted.eval()

    torch.manual_seed(seed)
    z = torch.randn(batch_size, gen_frozen.style_dim, device=device)
    mean_latent = gen_frozen.mean_latent(4096)

    img_src, _ = gen_frozen([z], truncation=truncation, truncation_latent=mean_latent)
    img_adapted, _ = gen_adapted(
        [z], truncation=truncation, truncation_latent=mean_latent
    )

    img_src = (img_src.clamp(-1, 1) + 1) / 2
    img_adapted = (img_adapted.clamp(-1, 1) + 1) / 2

    if composite_background:
        h, w = img_adapted.shape[-2:]
        mask = (
            foreground_mask_from_preset(preset, h, w, device)
            if preset is not None
            else foreground_mask(h, w, device)
        )
        img_adapted = composite_foreground(img_adapted, img_src, mask, background)

    combined = torch.empty(
        (batch_size * 2, *img_src.shape[1:]), device=device
    )
    combined[0::2] = img_src
    combined[1::2] = img_adapted
    return make_grid(combined, nrow=2, padding=10, pad_value=1.0)
