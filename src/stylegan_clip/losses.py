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
        total = (
            preset.lambda_dir * loss_dir
            + preset.lambda_glob * loss_glob
            + preset.lambda_id * loss_id
            + preset.lambda_neg * loss_neg
            + preset.lambda_tv * loss_tv
        )
        components = {
            "dir": loss_dir.item(),
            "glob": loss_glob.item(),
            "id": loss_id.item(),
            "neg": loss_neg.item(),
            "tv": loss_tv.item(),
        }
        return total, components
