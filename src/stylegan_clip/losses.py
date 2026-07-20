"""CLIP-лоссы для доменной адаптации генератора.

Один класс покрывает оба режима из экспериментов: одиночная CLIP-модель
и ансамбль из нескольких (лосс усредняется по моделям). Компоненты лосса:

* directional — косинус между сдвигом эмбеддингов картинок и сдвигом
  текстов (идея StyleGAN-NADA), устойчив к mode collapse;
* global — прямое притяжение картинки к target-промпту;
* identity — притяжение к CLIP-эмбеддингу исходной картинки;
* negative — ReLU-обрезанное отталкивание от негативного промпта
  (борьба с адверсариальным микротекстурным шумом);
* total variation — сглаживание высокочастотного шума в пикселях.
"""

from __future__ import annotations

from typing import Optional

import clip
import kornia.augmentation as K
import torch
import torch.nn as nn

from .presets import TrainingPreset

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class CLIPDirectionLoss(nn.Module):
    """Направленный CLIP-лосс с ансамблем моделей и аугментациями.

    Args:
        device: Устройство, на котором работают CLIP-модели.
        preset: Пресет с весами компонент (``lambda_*``), списком моделей
            (``clip_models``) и параметрами аугментаций.
    """

    def __init__(self, device: torch.device, preset: TrainingPreset) -> None:
        super().__init__()
        self.device = device
        self.preset = preset

        # Нейтральный серый для композита фона (в [0, 1]); мягкая маска
        # переднего плана кэшируется лениво по разрешению картинки.
        self.neutral = 0.5
        self._mask: Optional[torch.Tensor] = None
        self._mask_key: Optional[tuple[int, int]] = None

        self.models = nn.ModuleList()
        for model_name in preset.clip_models:
            model, _ = clip.load(model_name, device=device)
            model.eval()
            for param in model.parameters():
                param.requires_grad = False
            self.models.append(model)

        augmentations: list[nn.Module] = [
            K.RandomResizedCrop(
                (224, 224), scale=(preset.crop_scale_min, 1.0), ratio=(0.9, 1.1), p=1.0
            ),
            K.RandomHorizontalFlip(p=0.5),
        ]
        if preset.use_blur:
            augmentations.append(K.RandomGaussianBlur((5, 5), (1.5, 1.5), p=1.0))
        augmentations.append(
            K.Normalize(
                mean=torch.tensor(CLIP_MEAN, device=device),
                std=torch.tensor(CLIP_STD, device=device),
            )
        )
        self.augment = nn.Sequential(*augmentations)

    def foreground_mask(
        self, height: int, width: int, device: torch.device
    ) -> torch.Tensor:
        """Возвращает мягкую эллиптическую маску переднего плана ``(1, 1, H, W)``.

        Маска фиксированная (FFHQ выровнен): 1 внутри эллипса лица/волос,
        0 в углах-фоне, с сигмоидным переходом на границе. Кэшируется по
        разрешению.

        Args:
            height: Высота картинки в пикселях.
            width: Ширина картинки в пикселях.
            device: Устройство для тензора маски.

        Returns:
            Тензор маски в диапазоне [0, 1] формы ``(1, 1, H, W)``.
        """
        key = (height, width)
        if self._mask_key != key or self._mask is None or self._mask.device != device:
            p = self.preset
            ys = torch.linspace(0.0, 1.0, height, device=device).view(height, 1)
            xs = torch.linspace(0.0, 1.0, width, device=device).view(1, width)
            dist = torch.sqrt(
                ((xs - p.mask_center_x) / p.mask_radius_x) ** 2
                + ((ys - p.mask_center_y) / p.mask_radius_y) ** 2
            )
            mask = torch.sigmoid((1.0 - dist) / max(p.mask_softness, 1e-4))
            self._mask = mask.view(1, 1, height, width)
            self._mask_key = key
        return self._mask

    def encode_text(self, text: str) -> list[torch.Tensor]:
        """Кодирует текст всеми моделями ансамбля.

        Args:
            text: Промпт.

        Returns:
            Список L2-нормированных эмбеддингов, по одному на модель.
        """
        features = []
        with torch.no_grad():
            tokens = clip.tokenize(text).to(self.device)
            for model in self.models:
                feat = model.encode_text(tokens)
                features.append(feat / feat.norm(dim=-1, keepdim=True))
        return features

    def encode_image(self, images: torch.Tensor) -> list[torch.Tensor]:
        """Кодирует батч картинок с усреднением по аугментациям.

        Args:
            images: Тензор ``(B, 3, H, W)`` в диапазоне [-1, 1].

        Returns:
            Список L2-нормированных эмбеддингов ``(B, D)``, по одному
            на модель ансамбля.
        """
        images = (images + 1) / 2
        if self.preset.focus_foreground:
            # Композит переднего плана на нейтральный серый: CLIP не видит фон.
            mask = self.foreground_mask(images.shape[-2], images.shape[-1], images.device)
            images = images * mask + self.neutral * (1.0 - mask)
        batch = images.shape[0]
        augmented = self.augment(images.repeat(self.preset.num_augs, 1, 1, 1))

        features = []
        for model in self.models:
            feat = model.encode_image(augmented)
            feat = feat.view(self.preset.num_augs, batch, -1).mean(dim=0)
            features.append(feat / feat.norm(dim=-1, keepdim=True))
        return features

    def forward(
        self,
        img_src: torch.Tensor,
        img_adapted: torch.Tensor,
        text_src_feats: list[torch.Tensor],
        text_tgt_feats: list[torch.Tensor],
        text_neg_feats: Optional[list[torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Считает взвешенную сумму компонент лосса.

        Args:
            img_src: Картинки замороженного генератора, ``(B, 3, H, W)``
                в [-1, 1].
            img_adapted: Картинки адаптируемого генератора с теми же
                латентами.
            text_src_feats: Эмбеддинги source-промпта (``encode_text``).
            text_tgt_feats: Эмбеддинги target-промпта.
            text_neg_feats: Эмбеддинги негативного промпта или None.

        Returns:
            Кортеж из итогового лосса и словаря значений компонент
            (до умножения на веса) для логирования.
        """
        loss_dir = torch.tensor(0.0, device=self.device)
        loss_glob = torch.tensor(0.0, device=self.device)
        loss_id = torch.tensor(0.0, device=self.device)
        loss_neg = torch.tensor(0.0, device=self.device)

        with torch.no_grad():
            src_feats = self.encode_image(img_src)
        adapted_feats = self.encode_image(img_adapted)

        num_models = len(self.models)
        for i in range(num_models):
            delta_t = text_tgt_feats[i] - text_src_feats[i]
            delta_t = delta_t / delta_t.norm(dim=-1, keepdim=True)
            delta_i = adapted_feats[i] - src_feats[i]
            delta_i = delta_i / delta_i.norm(dim=-1, keepdim=True)

            loss_dir = loss_dir + 1.0 - torch.sum(delta_i * delta_t, dim=-1).mean()
            loss_glob = loss_glob + 1.0 - torch.sum(
                adapted_feats[i] * text_tgt_feats[i], dim=-1
            ).mean()
            if self.preset.lambda_id > 0:
                loss_id = loss_id + 1.0 - torch.sum(
                    adapted_feats[i] * src_feats[i], dim=-1
                ).mean()
            if text_neg_feats is not None:
                loss_neg = loss_neg + torch.relu(
                    torch.sum(adapted_feats[i] * text_neg_feats[i], dim=-1)
                ).mean()

        loss_dir = loss_dir / num_models
        loss_glob = loss_glob / num_models
        loss_id = loss_id / num_models
        loss_neg = loss_neg / num_models

        tv_h = torch.mean(torch.abs(img_adapted[:, :, 1:, :] - img_adapted[:, :, :-1, :]))
        tv_w = torch.mean(torch.abs(img_adapted[:, :, :, 1:] - img_adapted[:, :, :, :-1]))
        loss_tv = tv_h + tv_w

        preset = self.preset
        loss_bg = torch.tensor(0.0, device=self.device)
        if preset.focus_foreground and preset.lambda_bg > 0:
            mask = self.foreground_mask(
                img_adapted.shape[-2], img_adapted.shape[-1], img_adapted.device
            )
            bg_weight = (1.0 - mask).expand_as(img_adapted)
            denom = bg_weight.sum().clamp_min(1.0)
            if preset.bg_target == "flatten":
                # Схлопываем фон к его собственному среднему цвету (плоский фон).
                bg_mean = (img_adapted * (1.0 - mask)).sum(
                    dim=(2, 3), keepdim=True
                ) / (1.0 - mask).sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
                diff = (img_adapted - bg_mean) ** 2
            else:
                # preserve: держим фон равным замороженному генератору.
                diff = (img_adapted - img_src).abs()
            loss_bg = (diff * bg_weight).sum() / denom

        total = (
            preset.lambda_dir * loss_dir
            + preset.lambda_glob * loss_glob
            + preset.lambda_id * loss_id
            + preset.lambda_neg * loss_neg
            + preset.lambda_tv * loss_tv
            + preset.lambda_bg * loss_bg
        )
        components = {
            "dir": loss_dir.item(),
            "glob": loss_glob.item(),
            "id": loss_id.item(),
            "neg": loss_neg.item(),
            "tv": loss_tv.item(),
            "bg": loss_bg.item(),
        }
        return total, components
