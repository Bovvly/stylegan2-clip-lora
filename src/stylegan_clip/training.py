"""Цикл обучения доменной адаптации: G_frozen направляет G_train.

Схема обучения (CLIP-guided domain adaptation):

1. один и тот же латент z проходит через замороженный G_frozen и
   адаптируемый G_train;
2. CLIP-лосс двигает пару картинок вдоль текстового направления
   source → target;
3. обучаются только LoRA-матрицы (и, в геометрическом режиме,
   размороженные coarse-веса).
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torchvision.utils import save_image

from .generator import clone_frozen, load_generator
from .lora import build_optimizer, inject_lora, save_adapter
from .losses import CLIPDirectionLoss
from .masks import composite_foreground, foreground_mask_from_preset
from .presets import TrainingPreset
from .stylegan2 import Generator

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Фиксирует все источники случайности для воспроизводимости.

    Args:
        seed: Значение зерна.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_domain(
    target_prompt: str,
    negative_prompt: str = "",
    preset: Optional[TrainingPreset] = None,
    ckpt_path: str | Path = "stylegan2-ffhq-config-f.pt",
    output_dir: str | Path = "output_samples",
    adapter_path: str | Path = "checkpoints/adapter.pt",
    device: Optional[torch.device] = None,
    sample_every: int = 50,
    seed: Optional[int] = None,
) -> Generator:
    """Обучает LoRA-адаптер, переводящий генератор в целевой домен.

    Args:
        target_prompt: Текстовое описание целевого домена.
        negative_prompt: Негативный промпт; пустая строка отключает
            негативный лосс.
        preset: Пресет обучения; по умолчанию — ``TrainingPreset()``.
        ckpt_path: Путь к базовому чекпоинту StyleGAN2-FFHQ.
        output_dir: Директория для промежуточных превью.
        adapter_path: Путь для сохранения итогового чекпоинта адаптера.
        device: Устройство; по умолчанию CUDA при наличии.
        sample_every: Период (в итерациях) сохранения превью и логов.
        seed: Зерно генераторов случайности (None — не фиксировать).

    Returns:
        Обученный генератор с внедрённой LoRA.
    """
    preset = preset or TrainingPreset()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    if seed is not None:
        set_seed(seed)

    generator = load_generator(device, ckpt_path)
    gen_frozen = clone_frozen(generator)

    lora_params, base_params, mapping_params = inject_lora(generator, preset)
    optimizer = build_optimizer(lora_params, base_params, mapping_params, preset)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, preset.iterations // preset.grad_accum_steps)
        )
        if preset.use_scheduler
        else None
    )

    clip_loss = CLIPDirectionLoss(device, preset)
    scaler = torch.amp.GradScaler(device.type, enabled=use_cuda)

    text_src = clip_loss.encode_text(preset.source_prompt)
    text_tgt = clip_loss.encode_text(target_prompt)
    text_neg = clip_loss.encode_text(negative_prompt) if negative_prompt else None

    fixed_z = torch.randn(4, generator.style_dim, device=device)
    with torch.no_grad():
        mean_latent = gen_frozen.mean_latent(4096)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    Path(adapter_path).parent.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Старт обучения: %d итераций, batch=%d, grad_accum=%d, CLIP=%s",
        preset.iterations, preset.batch_size, preset.grad_accum_steps,
        ",".join(preset.clip_models),
    )

    for step in range(1, preset.iterations + 1):
        generator.train()
        if step == 1 or step % preset.grad_accum_steps == 1:
            optimizer.zero_grad(set_to_none=True)

        z = torch.randn(preset.batch_size, generator.style_dim, device=device)
        # Один и тот же noise для обоих генераторов: иначе directional-дельта
        # смешивает изменение весов с изменением шумовой реализации, и fine-слои
        # учатся «оружейно» усиливать noise injection (волнистые жгуты в волосах).
        noise = generator.make_noise()
        with torch.no_grad():
            img_src, _ = gen_frozen([z], noise=noise)
        img_adapted, _ = generator([z], noise=noise)

        with torch.amp.autocast(device.type, enabled=use_cuda):
            loss, components = clip_loss(
                img_src, img_adapted, text_src, text_tgt, text_neg_feats=text_neg
            )
            scaled_loss = loss / preset.grad_accum_steps

        scaler.scale(scaled_loss).backward()

        if step % preset.grad_accum_steps == 0:
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()

        if step % sample_every == 0 or step == 1:
            current_lr = optimizer.param_groups[0]["lr"]
            logger.info(
                "Шаг %04d/%d | loss=%.4f | dir=%.3f glob=%.3f id=%.3f neg=%.3f tv=%.4f bg=%.4f | lr=%.6f",
                step, preset.iterations, loss.item(),
                components["dir"], components["glob"], components["id"],
                components["neg"], components["tv"], components["bg"], current_lr,
            )
            generator.eval()
            with torch.no_grad():
                samples, _ = generator(
                    [fixed_z], truncation=1, truncation_latent=mean_latent
                )
                samples = (samples.clamp(-1, 1) + 1) / 2
                if preset.focus_foreground:
                    # Превью показываем уже с чистым фоном (композит), как на инференсе.
                    frozen_samples, _ = gen_frozen(
                        [fixed_z], truncation=1, truncation_latent=mean_latent
                    )
                    mask = foreground_mask_from_preset(
                        preset, samples.shape[-2], samples.shape[-1], samples.device
                    )
                    samples = composite_foreground(
                        samples, (frozen_samples.clamp(-1, 1) + 1) / 2, mask, "keep"
                    )
                save_image(samples, output_dir / f"step_{step:04d}.png", nrow=2)

    save_adapter(generator, preset, adapter_path)
    logger.info("Обучение завершено, превью — в %s", output_dir)
    return generator
