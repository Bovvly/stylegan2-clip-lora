"""Тесты LoRA-ядра: классификация слоёв, инъекция, roundtrip чекпоинта.

Запуск: ``uv run pytest`` (GPU не требуется — используется маленький
CPU-генератор).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from stylegan_clip import (
    STANDARD_PRESETS,
    LoRAParametrization,
    TrainingPreset,
    clone_frozen,
    get_lora_rank,
    inject_lora,
    load_adapter,
    save_adapter,
)
from stylegan_clip.lora import _is_to_rgb, _synthesis_layer_index
from stylegan_clip.stylegan2 import Generator


@pytest.fixture()
def tiny_generator() -> Generator:
    """Маленький CPU-генератор для быстрых тестов."""
    return Generator(size=64, style_dim=64, n_mlp=2, channel_multiplier=1)


def test_layer_index_exact_matching() -> None:
    """Индекс слоя извлекается по сегментам, а не подстрокой."""
    assert _synthesis_layer_index("input") == -1
    assert _synthesis_layer_index("conv1.conv") == 0
    assert _synthesis_layer_index("convs.1.conv") == 2
    assert _synthesis_layer_index("convs.12.conv") == 13
    assert _synthesis_layer_index("to_rgbs.3.conv") is None
    assert _is_to_rgb("to_rgb1.conv")
    assert _is_to_rgb("to_rgbs.2.conv")


def test_rank_assignment_by_group() -> None:
    """Ранг берётся из группы слоя; fine-слои не путаются с coarse."""
    preset = STANDARD_PRESETS["surface_texture"]
    assert get_lora_rank("convs.2.conv", preset) == preset.coarse_rank
    assert get_lora_rank("convs.6.conv", preset) == preset.middle_rank
    assert get_lora_rank("convs.12.conv", preset) == preset.fine_rank
    assert get_lora_rank("to_rgbs.0.conv", preset) == preset.rgb_rank


@pytest.mark.parametrize(
    "shape", [(1, 8, 4, 3, 3), (8, 4, 3, 3), (8, 4)], ids=["5d", "4d", "2d"]
)
def test_parametrization_zero_init(shape: tuple[int, ...]) -> None:
    """На старте LoRA-дельта нулевая: выход слоя не меняется."""
    weight = torch.randn(shape)
    parametrization = LoRAParametrization(torch.Size(shape), rank=4, alpha=4)
    assert torch.allclose(parametrization(weight), weight)


def test_injection_preserves_output(tiny_generator: Generator) -> None:
    """Инъекция LoRA не меняет картинку до первого шага обучения."""
    frozen = clone_frozen(tiny_generator)
    preset = TrainingPreset(
        unfreeze_coarse=True, coarse_rank=4, middle_rank=4, fine_rank=4, rgb_rank=4
    )
    inject_lora(tiny_generator, preset)

    z = torch.randn(2, 64)
    torch.manual_seed(0)
    img_adapted, _ = tiny_generator([z])
    torch.manual_seed(0)
    img_frozen, _ = frozen([z])
    assert torch.allclose(img_adapted, img_frozen, atol=1e-5)


def test_adapter_roundtrip(tiny_generator: Generator, tmp_path: Path) -> None:
    """Сохранённый адаптер полностью восстанавливает поведение генератора."""
    frozen = clone_frozen(tiny_generator)
    preset = TrainingPreset(
        unfreeze_coarse=True, coarse_rank=4, middle_rank=4, fine_rank=4, rgb_rank=4
    )
    lora_params, base_params, _ = inject_lora(tiny_generator, preset)
    with torch.no_grad():
        for param in lora_params + base_params:
            param.add_(torch.randn_like(param) * 0.01)

    adapter_path = tmp_path / "adapter.pt"
    save_adapter(tiny_generator, preset, adapter_path)

    restored = Generator(size=64, style_dim=64, n_mlp=2, channel_multiplier=1)
    restored.load_state_dict(frozen.state_dict())
    loaded_preset = load_adapter(restored, adapter_path)
    assert loaded_preset == preset

    z = torch.randn(2, 64)
    torch.manual_seed(0)
    img_trained, _ = tiny_generator([z])
    torch.manual_seed(0)
    img_restored, _ = restored([z])
    assert torch.allclose(img_restored, img_trained, atol=1e-5)
