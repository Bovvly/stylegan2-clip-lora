"""Фиксированная маска переднего плана для выровненных FFHQ-лиц.

Все лица StyleGAN2-FFHQ отцентрированы и выровнены одинаково, поэтому маску
лица/волос можно задать геометрически, без сегментирующей сети. Один и тот же
эллипс используется и в лоссе (маскирование входа CLIP), и на инференсе
(композит переднего плана поверх чистого фона).
"""

from __future__ import annotations

import torch

from .presets import TrainingPreset


def foreground_mask(
    height: int,
    width: int,
    device: torch.device,
    center_x: float = 0.5,
    center_y: float = 0.48,
    radius_x: float = 0.46,
    radius_y: float = 0.60,
    softness: float = 0.10,
) -> torch.Tensor:
    """Строит мягкую эллиптическую маску переднего плана ``(1, 1, H, W)``.

    Args:
        height: Высота картинки в пикселях.
        width: Ширина картинки в пикселях.
        device: Устройство для тензора маски.
        center_x: Центр эллипса по X (доля ширины).
        center_y: Центр эллипса по Y (доля высоты).
        radius_x: Полуось по X (доля ширины).
        radius_y: Полуось по Y (доля высоты).
        softness: Ширина сигмоидного перехода на границе; 0 — жёсткий край.

    Returns:
        Маска в диапазоне [0, 1]: ~1 внутри эллипса лица/волос, ~0 в углах-фоне.
    """
    ys = torch.linspace(0.0, 1.0, height, device=device).view(height, 1)
    xs = torch.linspace(0.0, 1.0, width, device=device).view(1, width)
    dist = torch.sqrt(
        ((xs - center_x) / radius_x) ** 2 + ((ys - center_y) / radius_y) ** 2
    )
    mask = torch.sigmoid((1.0 - dist) / max(softness, 1e-4))
    return mask.view(1, 1, height, width)


def composite_foreground(
    foreground: torch.Tensor,
    background: torch.Tensor,
    mask: torch.Tensor,
    mode: str = "keep",
    blur_sigma: float = 12.0,
) -> torch.Tensor:
    """Склеивает передний план поверх фона по мягкой маске.

    Ключевая идея защиты от «взлома» фона: лицо берём из адаптированного
    генератора, а фон — из чистого источника (замороженный генератор),
    поэтому артефакты адаптера в фон не попадают в принципе.

    Args:
        foreground: Передний план (адаптированный генератор), ``(B, C, H, W)``.
        background: Источник фона (замороженный генератор), ``(B, C, H, W)``,
            в том же диапазоне значений, что и ``foreground``.
        mask: Маска переднего плана ``(1, 1, H, W)`` или ``(B, 1, H, W)`` в [0, 1].
        mode: Что делать с фоном: ``"keep"`` — фон как есть (чистое боке);
            ``"blur"`` — дополнительно размыть фон гауссом; ``"flatten"`` —
            залить фон его собственным средним цветом (плоский фон).
        blur_sigma: Сигма гауссова размытия для ``mode="blur"``.

    Returns:
        Композит ``foreground · mask + bg · (1 − mask)`` формы ``(B, C, H, W)``.
    """
    bg_region = 1.0 - mask
    if mode == "flatten":
        denom = bg_region.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
        mean_color = (background * bg_region).sum(dim=(2, 3), keepdim=True) / denom
        bg = mean_color.expand_as(background)
    elif mode == "blur":
        from torchvision.transforms.functional import gaussian_blur

        ksize = max(3, int(blur_sigma * 4) | 1)  # нечётный размер ядра
        bg = gaussian_blur(background, kernel_size=[ksize, ksize], sigma=[blur_sigma, blur_sigma])
    else:
        bg = background
    return foreground * mask + bg * (1.0 - mask)


def foreground_mask_from_preset(
    preset: TrainingPreset, height: int, width: int, device: torch.device
) -> torch.Tensor:
    """Строит маску по геометрическим параметрам пресета.

    Args:
        preset: Пресет с полями ``mask_*``.
        height: Высота картинки в пикселях.
        width: Ширина картинки в пикселях.
        device: Устройство для тензора маски.

    Returns:
        Маска переднего плана ``(1, 1, H, W)`` в диапазоне [0, 1].
    """
    return foreground_mask(
        height,
        width,
        device,
        center_x=preset.mask_center_x,
        center_y=preset.mask_center_y,
        radius_x=preset.mask_radius_x,
        radius_y=preset.mask_radius_y,
        softness=preset.mask_softness,
    )
