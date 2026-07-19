"""LoRA-адаптация синтез-сети StyleGAN2.

Слои генератора делятся на группы по разрешению (coarse / middle / fine /
to_rgb), каждой группе назначается свой ранг LoRA из пресета. Coarse-группа
опционально размораживается целиком — для доменов со сломом геометрии.

Чекпоинт адаптера самодостаточен: в нём лежат все обучаемые параметры
(LoRA-матрицы, размороженные базовые веса, голова mapping) и сам пресет,
по которому при загрузке восстанавливается структура параметризаций.
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.utils.parametrize as parametrize

from .presets import TrainingPreset

logger = logging.getLogger(__name__)

COARSE_UNFREEZE_MAX_INDEX = 3
COARSE_MAX_INDEX = 5
MIDDLE_MAX_INDEX = 7


def _synthesis_layer_index(module_name: str) -> Optional[int]:
    """Определяет порядковый номер слоя синтез-сети по имени модуля.

    Нумерация сквозная: ``input`` и ``conv1`` (разрешение 4px) считаются
    слоем -1 и 0, ``convs.i`` — слоем ``i + 1``. Сопоставление идёт по
    сегментам имени, а не подстрокой: в исходном ноутбуке проверка
    ``'convs.1' in name`` ошибочно относила ``convs.10``–``convs.15``
    к coarse-группе.

    Args:
        module_name: Полное имя модуля из ``generator.named_modules()``.

    Returns:
        Номер слоя или None, если модуль не относится к synthesis-конвейеру
        (например, ``to_rgb``).
    """
    segments = module_name.split(".")
    if "input" in segments:
        return -1
    if "conv1" in segments:
        return 0
    if "convs" in segments:
        idx_pos = segments.index("convs") + 1
        if idx_pos < len(segments) and segments[idx_pos].isdigit():
            return int(segments[idx_pos]) + 1
    return None


def _is_to_rgb(module_name: str) -> bool:
    """Проверяет, относится ли модуль к выходным to_rgb-слоям."""
    return any(seg.startswith("to_rgb") for seg in module_name.split("."))


class LoRAParametrization(nn.Module):
    """Низкоранговая аддитивная параметризация весового тензора.

    К исходному весу W добавляется дельта B @ A, масштабированная на
    alpha / rank. Матрица B инициализируется нулями, поэтому в момент
    инъекции поведение генератора не меняется.

    Args:
        weight_shape: Форма исходного тензора весов. Поддерживаются
            5D-веса модулированных свёрток StyleGAN2
            ``(1, out_c, in_c, k_h, k_w)``, 4D-веса обычных свёрток и
            2D-веса линейных слоёв.
        rank: Ранг разложения.
        alpha: Масштаб дельты; при ``alpha == rank`` множитель равен 1.
    """

    def __init__(self, weight_shape: torch.Size, rank: int, alpha: float = 1.0) -> None:
        super().__init__()
        self.rank = rank
        self.alpha = alpha

        if len(weight_shape) == 5:
            _, out_c, in_c, k_h, k_w = weight_shape
            in_features, out_features = in_c * k_h * k_w, out_c
        elif len(weight_shape) == 4:
            out_c, in_c, k_h, k_w = weight_shape
            in_features, out_features = in_c * k_h * k_w, out_c
        elif len(weight_shape) == 2:
            out_features, in_features = weight_shape
        else:
            raise ValueError(f"Неподдерживаемая размерность весов: {tuple(weight_shape)}")

        self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=5)
        nn.init.zeros_(self.lora_B)

    def forward(self, original_weight: torch.Tensor) -> torch.Tensor:
        lora_delta = (self.lora_B @ self.lora_A).view_as(original_weight)
        return original_weight + lora_delta * (self.alpha / self.rank)


def get_lora_rank(module_name: str, preset: TrainingPreset) -> int:
    """Возвращает ранг LoRA для модуля по его положению в синтез-сети.

    Args:
        module_name: Полное имя модуля из ``generator.named_modules()``.
        preset: Пресет с рангами по группам слоёв.

    Returns:
        Ранг группы; 0 означает «группу не адаптировать».
    """
    if _is_to_rgb(module_name):
        return preset.rgb_rank
    index = _synthesis_layer_index(module_name)
    if index is None:
        return preset.middle_rank
    if index <= COARSE_MAX_INDEX:
        return preset.coarse_rank
    if index <= MIDDLE_MAX_INDEX:
        return preset.middle_rank
    return preset.fine_rank


def inject_lora(
    generator: nn.Module, preset: TrainingPreset
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
    """Замораживает генератор и внедряет LoRA согласно пресету.

    Mapping-сеть (`style`) остаётся замороженной; при
    ``preset.train_mapping_head=True`` размораживается её последний слой.
    Coarse-слои (константный вход ``input``, ``conv1``, ``convs.0``–``convs.3``)
    при ``preset.unfreeze_coarse=True`` не получают LoRA, а размораживаются
    целиком (вместе с bias).

    Args:
        generator: Генератор StyleGAN2 (модифицируется на месте).
        preset: Пресет с рангами и флагами разморозки.

    Returns:
        Кортеж ``(lora_params, base_params, mapping_params)`` — группы
        обучаемых параметров для оптимизатора.
    """
    lora_params: list[nn.Parameter] = []
    base_params: list[nn.Parameter] = []
    mapping_params: list[nn.Parameter] = []

    for param in generator.parameters():
        param.requires_grad = False

    for name, module in generator.named_modules():
        if not (hasattr(module, "weight") and isinstance(module.weight, nn.Parameter)):
            continue
        if name == "style" or name.startswith("style."):
            continue

        index = _synthesis_layer_index(name)
        is_coarse = (
            index is not None
            and index <= COARSE_UNFREEZE_MAX_INDEX
            and not _is_to_rgb(name)
        )
        if is_coarse and preset.unfreeze_coarse:
            module.weight.requires_grad = True
            base_params.append(module.weight)
            if getattr(module, "bias", None) is not None:
                module.bias.requires_grad = True
                base_params.append(module.bias)
            continue

        if len(module.weight.shape) < 2:
            continue
        rank = get_lora_rank(name, preset)
        if rank <= 0:
            continue
        parametrization = LoRAParametrization(module.weight.shape, rank, alpha=rank)
        parametrization = parametrization.to(module.weight.device)
        parametrize.register_parametrization(module, "weight", parametrization)
        lora_params.extend([parametrization.lora_A, parametrization.lora_B])

    if preset.train_mapping_head:
        head = [m for m in generator.style.modules() if hasattr(m, "weight")][-1]
        for param in head.parameters():
            param.requires_grad = True
            mapping_params.append(param)

    logger.info(
        "LoRA внедрена: %d LoRA-тензоров, %d базовых, %d mapping",
        len(lora_params), len(base_params), len(mapping_params),
    )
    return lora_params, base_params, mapping_params


def build_optimizer(
    lora_params: list[nn.Parameter],
    base_params: list[nn.Parameter],
    mapping_params: list[nn.Parameter],
    preset: TrainingPreset,
) -> torch.optim.Adam:
    """Собирает Adam с отдельными learning rate по группам параметров.

    Args:
        lora_params: LoRA-матрицы (lr ``preset.lr_lora``).
        base_params: Размороженные базовые веса (lr ``preset.lr_base``).
        mapping_params: Параметры головы mapping (lr ``preset.lr_mapping``).
        preset: Источник значений learning rate.

    Returns:
        Оптимизатор Adam (fused-режим на CUDA).
    """
    groups = [{"params": lora_params, "lr": preset.lr_lora}]
    if base_params:
        groups.append({"params": base_params, "lr": preset.lr_base})
    if mapping_params:
        groups.append({"params": mapping_params, "lr": preset.lr_mapping})
    return torch.optim.Adam(
        groups, betas=(0.9, 0.999), fused=torch.cuda.is_available()
    )


def save_adapter(
    generator: nn.Module, preset: TrainingPreset, save_path: str | Path
) -> None:
    """Сохраняет самодостаточный чекпоинт адаптера.

    В чекпоинт попадают все обучаемые параметры генератора: LoRA-матрицы,
    размороженные coarse-веса и голова mapping (если обучалась), а также
    пресет — по нему при загрузке восстанавливается структура LoRA.

    Args:
        generator: Обученный генератор с внедрённой LoRA.
        preset: Пресет, с которым выполнялось обучение.
        save_path: Путь к выходному ``.pt``-файлу.
    """
    state = {
        name: param.detach().cpu()
        for name, param in generator.named_parameters()
        if param.requires_grad
    }
    if not state:
        raise RuntimeError("Обучаемые параметры не найдены: адаптер пуст.")

    checkpoint = {"preset": asdict(preset), "state": state}
    torch.save(checkpoint, save_path)
    logger.info("Адаптер сохранён: %s (%d тензоров)", save_path, len(state))


def load_adapter(
    generator: nn.Module,
    adapter_path: str | Path,
    device: Optional[torch.device] = None,
) -> TrainingPreset:
    """Загружает чекпоинт адаптера в чистый генератор.

    Восстанавливает структуру LoRA по пресету из чекпоинта и накатывает
    сохранённые веса. Генератор должен быть свежезагруженным (без ранее
    внедрённых параметризаций).

    Args:
        generator: Генератор StyleGAN2 с базовыми FFHQ-весами.
        adapter_path: Путь к чекпоинту, созданному ``save_adapter``.
        device: Устройство для загрузки весов (по умолчанию — устройство
            генератора).

    Returns:
        Пресет, с которым обучался адаптер.

    Raises:
        KeyError: Если ключи чекпоинта не совпали со структурой генератора.
    """
    checkpoint = torch.load(adapter_path, map_location="cpu", weights_only=True)
    preset = TrainingPreset(**{
        **checkpoint["preset"],
        "clip_models": tuple(checkpoint["preset"]["clip_models"]),
    })

    inject_lora(generator, preset)

    own_params = dict(generator.named_parameters())
    unknown = [k for k in checkpoint["state"] if k not in own_params]
    if unknown:
        raise KeyError(
            f"Чекпоинт не совпадает со структурой генератора, лишние ключи: {unknown[:5]}"
        )

    with torch.no_grad():
        for name, tensor in checkpoint["state"].items():
            own_params[name].copy_(tensor)

    if device is not None:
        generator.to(device)
    logger.info(
        "Адаптер загружен: %s (%d тензоров)", adapter_path, len(checkpoint["state"])
    )
    return preset
