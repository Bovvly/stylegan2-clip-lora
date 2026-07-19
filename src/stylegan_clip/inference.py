"""Инференс: генерация сравнений «оригинал vs адаптированный домен»."""

from __future__ import annotations

from typing import Optional

import torch
from torchvision.utils import make_grid

from .stylegan2 import Generator


@torch.no_grad()
def compare_generators(
    gen_frozen: Generator,
    gen_adapted: Generator,
    batch_size: int = 3,
    seed: int = 42,
    truncation: float = 0.7,
    device: Optional[torch.device] = None,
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

    combined = torch.empty(
        (batch_size * 2, *img_src.shape[1:]), device=device
    )
    combined[0::2] = img_src
    combined[1::2] = img_adapted
    return make_grid(combined, nrow=2, padding=10, pad_value=1.0)
