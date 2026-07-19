"""Вендоренная реализация StyleGAN2.

Источник: https://github.com/rosinality/stylegan2-pytorch (MIT).
CUDA-ядра в `op/` распространяются по лицензии NVIDIA Source Code License-NC
(см. `licenses/`). Локальные изменения относительно оригинала:

* абсолютные импорты заменены на относительные (`from .op import ...`);
* компиляция CUDA-расширений выполняется только при наличии GPU,
  на CPU используются нативные PyTorch-реализации.
"""

from .model import Generator

__all__ = ["Generator"]
