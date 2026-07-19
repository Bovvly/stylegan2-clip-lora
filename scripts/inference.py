"""CLI-инференс: сетка сравнения «оригинал vs адаптированный домен».

Пример:
    python scripts/inference.py --adapter checkpoints/adapter.pt \\
        --batch 3 --seed 42 --out result.png
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch
from torchvision.utils import save_image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stylegan_clip import (  # noqa: E402
    compare_generators,
    load_adapter,
    load_generator,
)


def build_parser() -> argparse.ArgumentParser:
    """Собирает парсер аргументов командной строки."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--adapter", required=True, help="Путь к чекпоинту адаптера (.pt)"
    )
    parser.add_argument(
        "--ckpt", default="stylegan2-ffhq-config-f.pt",
        help="Путь к базовому чекпоинту StyleGAN2-FFHQ",
    )
    parser.add_argument("--batch", type=int, default=3, help="Число лиц в сравнении")
    parser.add_argument("--seed", type=int, default=42, help="Зерно латентов")
    parser.add_argument(
        "--truncation", type=float, default=0.7, help="Коэффициент truncation trick"
    )
    parser.add_argument("--out", default="comparison.png", help="Путь выходной картинки")
    return parser


def main() -> None:
    """Точка входа CLI инференса."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(name)s | %(message)s"
    )
    args = build_parser().parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen_frozen = load_generator(device, args.ckpt)
    gen_adapted = load_generator(device, args.ckpt)
    load_adapter(gen_adapted, args.adapter, device)

    grid = compare_generators(
        gen_frozen, gen_adapted,
        batch_size=args.batch, seed=args.seed, truncation=args.truncation,
    )
    save_image(grid, args.out)
    logging.getLogger(__name__).info("Сравнение сохранено: %s", args.out)


if __name__ == "__main__":
    main()
