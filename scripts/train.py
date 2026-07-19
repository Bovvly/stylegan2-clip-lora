"""CLI-запуск обучения доменного адаптера.

Примеры:
    # Воспроизведение эксперимента из отчёта
    python scripts/train.py --experiment goblin_3clip

    # Свой домен на стандартном пресете
    python scripts/train.py --preset geometry_shift \\
        --target-prompt "a portrait of a zombie, rotten skin" \\
        --negative-prompt "photorealistic, blurry"

    # Точечное переопределение полей пресета
    python scripts/train.py --experiment winx_2d_geometry \\
        --override lambda_id=0.03 --override iterations=500
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import fields, replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stylegan_clip import (  # noqa: E402
    EXPERIMENTS,
    STANDARD_PRESETS,
    TrainingPreset,
    train_domain,
)


def apply_overrides(preset: TrainingPreset, overrides: list[str]) -> TrainingPreset:
    """Применяет к пресету переопределения вида ``ключ=значение``.

    Тип значения выводится из аннотации соответствующего поля датакласса;
    кортежи (например, ``clip_models``) задаются через запятую.

    Args:
        preset: Исходный пресет.
        overrides: Строки ``key=value`` из аргумента ``--override``.

    Returns:
        Новый пресет с применёнными изменениями.

    Raises:
        ValueError: Если ключ не является полем ``TrainingPreset``.
    """
    field_types = {f.name: type(getattr(preset, f.name)) for f in fields(preset)}
    changes: dict[str, object] = {}
    for item in overrides:
        key, _, raw = item.partition("=")
        if key not in field_types:
            raise ValueError(f"Неизвестное поле пресета: {key}")
        target_type = field_types[key]
        if target_type is bool:
            changes[key] = raw.lower() in ("1", "true", "yes")
        elif target_type is tuple:
            changes[key] = tuple(part.strip() for part in raw.split(","))
        else:
            changes[key] = target_type(raw)
    return replace(preset, **changes)


def build_parser() -> argparse.ArgumentParser:
    """Собирает парсер аргументов командной строки."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--experiment", choices=sorted(EXPERIMENTS), default=None,
        help="Имя воспроизводимого эксперимента из отчёта",
    )
    source.add_argument(
        "--preset", choices=sorted(STANDARD_PRESETS), default=None,
        help="Стандартный пресет для собственного домена",
    )
    parser.add_argument("--target-prompt", default=None, help="Описание целевого домена")
    parser.add_argument("--negative-prompt", default="", help="Негативный промпт")
    parser.add_argument(
        "--override", action="append", default=[], metavar="KEY=VALUE",
        help="Переопределение поля пресета (можно повторять)",
    )
    parser.add_argument(
        "--ckpt", default="stylegan2-ffhq-config-f.pt",
        help="Путь к базовому чекпоинту StyleGAN2-FFHQ",
    )
    parser.add_argument(
        "--output-dir", default="output_samples", help="Директория превью обучения"
    )
    parser.add_argument(
        "--adapter-path", default="checkpoints/adapter.pt",
        help="Куда сохранить чекпоинт адаптера",
    )
    parser.add_argument("--sample-every", type=int, default=50, help="Период превью")
    parser.add_argument("--seed", type=int, default=None, help="Зерно случайности")
    parser.add_argument(
        "--list", action="store_true", help="Показать эксперименты и выйти"
    )
    return parser


def main() -> None:
    """Точка входа CLI обучения."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(name)s | %(message)s"
    )
    args = build_parser().parse_args()

    if args.list:
        for name, config in EXPERIMENTS.items():
            print(f"{name:36s} {config.comment}")
        return

    if args.experiment:
        config = EXPERIMENTS[args.experiment]
        preset = config.preset
        target_prompt = args.target_prompt or config.target_prompt
        negative_prompt = args.negative_prompt or config.negative_prompt
    else:
        if not args.target_prompt:
            raise SystemExit("Нужен --target-prompt (или --experiment).")
        preset = STANDARD_PRESETS[args.preset or "light_style"]
        target_prompt = args.target_prompt
        negative_prompt = args.negative_prompt

    preset = apply_overrides(preset, args.override)

    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    train_domain(
        target_prompt=target_prompt,
        negative_prompt=negative_prompt,
        preset=preset,
        ckpt_path=args.ckpt,
        output_dir=args.output_dir,
        adapter_path=args.adapter_path,
        sample_every=args.sample_every,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
