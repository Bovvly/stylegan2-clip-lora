"""Инференс-движок: генерация, сравнение и проекция фото в домен.

``torch`` и StyleGAN2 импортируются лениво при первом реальном обращении,
поэтому в окружении без GPU/чекпоинта сервис остаётся живым, а движок честно
сообщает о недоступности через :class:`EngineUnavailable`. Загруженные
генераторы кэшируются, доступ к моделям сериализуется блокировкой — на одной
GPU одновременно идёт не более одной тяжёлой операции.
"""

from __future__ import annotations

import io
import logging
import threading
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

from .config import get_settings
from . import registry

if TYPE_CHECKING:  # pragma: no cover - только для подсказок типов
    import torch
    from PIL import Image

logger = logging.getLogger(__name__)

BASE_MODEL_ID = "__base__"
_MAX_CACHED_ADAPTERS = 3

_lock = threading.Lock()
_frozen_generator: Any = None
_adapter_cache: "OrderedDict[str, Any]" = OrderedDict()


class EngineUnavailable(RuntimeError):
    """Тяжёлый инференс недоступен (нет ``torch``, GPU или чекпоинта)."""


def _torch():
    """Лениво импортирует ``torch``.

    Returns:
        Модуль ``torch`` или ``None``, если он не установлен.
    """
    try:
        import torch  # noqa: PLC0415
    except ImportError:
        return None
    return torch


def readiness() -> dict[str, Any]:
    """Определяет фактическую готовность движка к реальному инференсу.

    Returns:
        Словарь со статусом: наличие ``torch``, CUDA, базового чекпоинта,
        выбранное устройство, итоговый флаг ``ready`` и признак ``demo``.
    """
    settings = get_settings()
    torch = _torch()
    torch_available = torch is not None
    cuda = bool(torch_available and torch.cuda.is_available())
    ckpt_present = settings.base_ckpt.exists()
    ready = torch_available and ckpt_present and not settings.force_demo
    device = "cuda" if cuda else "cpu"
    return {
        "ready": ready,
        "demo": not ready,
        "torch": torch_available,
        "cuda": cuda,
        "device": device if torch_available else None,
        "base_ckpt_present": ckpt_present,
        "base_ckpt": str(settings.base_ckpt),
        "force_demo": settings.force_demo,
    }


def _require_ready() -> "torch.device":
    """Проверяет готовность движка и возвращает рабочее устройство.

    Returns:
        Устройство ``torch`` для инференса.

    Raises:
        EngineUnavailable: Если движок не готов (нет ``torch``/чекпоинта или
            включён принудительный демо-режим).
    """
    status = readiness()
    if not status["ready"]:
        if not status["torch"]:
            reason = "PyTorch не установлен в этом окружении."
        elif not status["base_ckpt_present"]:
            reason = (
                "Базовый чекпоинт StyleGAN2-FFHQ не найден "
                f"({status['base_ckpt']}). Скачайте его и перезапустите сервис."
            )
        elif status["force_demo"]:
            reason = "Включён принудительный демо-режим (STYLEGAN_CLIP_DEMO=1)."
        else:
            reason = "Инференс недоступен."
        raise EngineUnavailable(reason)
    torch = _torch()
    return torch.device(status["device"])


def _get_frozen(device: "torch.device") -> Any:
    """Возвращает (с ленивой загрузкой) замороженный базовый генератор.

    Args:
        device: Целевое устройство.

    Returns:
        Экземпляр базового генератора StyleGAN2-FFHQ в режиме ``eval``.
    """
    global _frozen_generator
    if _frozen_generator is None:
        from stylegan_clip import load_generator  # noqa: PLC0415

        settings = get_settings()
        _frozen_generator = load_generator(device, settings.base_ckpt).eval()
        logger.info("Базовый генератор загружен в кэш движка")
    return _frozen_generator


def _get_adapted(model_id: str, device: "torch.device") -> Any:
    """Возвращает генератор с загруженным адаптером указанной модели.

    Реализован LRU-кэш на несколько адаптеров, чтобы переключение между
    доменами в галерее не требовало повторной загрузки весов.

    Args:
        model_id: Идентификатор модели галереи.
        device: Целевое устройство.

    Returns:
        Генератор StyleGAN2 с внедрённым и загруженным адаптером.

    Raises:
        EngineUnavailable: Если у модели нет скачиваемых весов.
    """
    if model_id in _adapter_cache:
        _adapter_cache.move_to_end(model_id)
        return _adapter_cache[model_id]

    weights = registry.weights_path(model_id)
    if weights is None:
        raise EngineUnavailable(
            "У выбранной модели нет весов адаптера — обучите её на вкладке "
            "«Обучение», чтобы генерировать в этом домене."
        )

    from stylegan_clip import load_adapter, load_generator  # noqa: PLC0415

    settings = get_settings()
    generator = load_generator(device, settings.base_ckpt)
    load_adapter(generator, weights, device)
    generator.eval()

    _adapter_cache[model_id] = generator
    _adapter_cache.move_to_end(model_id)
    while len(_adapter_cache) > _MAX_CACHED_ADAPTERS:
        evicted, _ = _adapter_cache.popitem(last=False)
        logger.info("Адаптер вытеснен из кэша: %s", evicted)
    return generator


def invalidate(model_id: Optional[str] = None) -> None:
    """Сбрасывает кэш генераторов (например, после обучения новой модели).

    Args:
        model_id: Конкретная модель для сброса; ``None`` — очистить весь
            кэш адаптеров.
    """
    with _lock:
        if model_id is None:
            _adapter_cache.clear()
        else:
            _adapter_cache.pop(model_id, None)


def _to_pil(tensor: "torch.Tensor") -> "Image.Image":
    """Конвертирует тензор ``(3, H, W)`` в диапазоне [0, 1] в ``PIL.Image``.

    Args:
        tensor: Тензор изображения.

    Returns:
        Изображение ``PIL`` в режиме RGB.
    """
    from torchvision.transforms.functional import to_pil_image  # noqa: PLC0415

    return to_pil_image(tensor.clamp(0, 1).cpu())


def generate(
    model_id: str,
    seed: int = 42,
    truncation: float = 0.7,
    batch: int = 1,
    compare: bool = True,
) -> "Image.Image":
    """Генерирует лица выбранной моделью, опционально в режиме сравнения.

    Args:
        model_id: Идентификатор модели галереи или :data:`BASE_MODEL_ID`
            для базового FFHQ-генератора.
        seed: Зерно латентов (смена зерна даёт новые лица).
        truncation: Коэффициент truncation trick.
        batch: Число генерируемых лиц.
        compare: Если ``True`` и у модели есть адаптер — вернуть сетку
            «оригинал vs домен»; иначе только результат домена.

    Returns:
        Готовое изображение ``PIL`` (одиночное лицо или сетка).

    Raises:
        EngineUnavailable: Если движок не готов к инференсу.
    """
    import torch  # noqa: PLC0415
    from torchvision.utils import make_grid  # noqa: PLC0415

    from stylegan_clip import compare_generators  # noqa: PLC0415

    batch = max(1, min(batch, 6))
    logger.info(f"Начало генерации: model_id={model_id}, seed={seed}, batch={batch}, compare={compare}")
    with _lock:
        device = _require_ready()
        logger.info(f"Используется устройство {device}, загрузка базового генератора...")
        frozen = _get_frozen(device)

        if model_id == BASE_MODEL_ID:
            logger.info("Генерация через базовую модель...")
            with torch.no_grad():
                torch.manual_seed(seed)
                z = torch.randn(batch, frozen.style_dim, device=device)
                mean_latent = frozen.mean_latent(4096)
                img, _ = frozen([z], truncation=truncation, truncation_latent=mean_latent)
            img = (img.clamp(-1, 1) + 1) / 2
            grid = make_grid(img, nrow=min(batch, 3), padding=10, pad_value=1.0)
            logger.info("Генерация (базовая) завершена успешно.")
            return _to_pil(grid)

        logger.info("Загрузка доменного адаптера...")
        adapted = _get_adapted(model_id, device)  # бросит EngineUnavailable без весов
        if compare:
            logger.info("Режим сравнения включен. Генерация сетки (compare_generators)...")
            grid = compare_generators(
                frozen, adapted, batch_size=batch, seed=seed, truncation=truncation
            )
            logger.info("Генерация сетки завершена успешно.")
            return _to_pil(grid)

        logger.info("Генерация через адаптированную модель (без сравнения)...")
        with torch.no_grad():
            torch.manual_seed(seed)
            z = torch.randn(batch, frozen.style_dim, device=device)
            mean_latent = frozen.mean_latent(4096)
            img, _ = adapted([z], truncation=truncation, truncation_latent=mean_latent)
        img = (img.clamp(-1, 1) + 1) / 2
        grid = make_grid(img, nrow=min(batch, 3), padding=10, pad_value=1.0)
        logger.info("Генерация (домен) завершена успешно.")
        return _to_pil(grid)


def _prepare_target(image: "Image.Image", size: int, device: "torch.device") -> "torch.Tensor":
    """Готовит загруженное фото к проекции: квадратный кроп и нормировка.

    Args:
        image: Исходное изображение пользователя.
        size: Целевой размер стороны.
        device: Устройство для тензора.

    Returns:
        Тензор ``(1, 3, size, size)`` в диапазоне [-1, 1].
    """
    from torchvision.transforms.functional import (  # noqa: PLC0415
        center_crop,
        resize,
        to_tensor,
    )

    image = image.convert("RGB")
    short_side = min(image.size)
    image = center_crop(image, [short_side, short_side])
    tensor = to_tensor(resize(image, [size, size])).unsqueeze(0).to(device)
    return tensor * 2 - 1


def project_image(
    image: "Image.Image",
    model_id: str,
    steps: int = 220,
    seed: int = 0,
    progress_cb: Optional[Callable[[int, int, float], None]] = None,
) -> "Image.Image":
    """Проецирует фото в латент StyleGAN2 и прогоняет через домен.

    Реализована оптимизационная GAN-инверсия в пространстве ``W+``: латент
    подбирается так, чтобы замороженный генератор восстановил загруженное
    лицо (пиксельный L2 + перцептивная близость по CLIP). Затем тот же латент
    подаётся в адаптированный генератор — получается честная пара
    «реконструкция vs тот же человек в целевом домене».

    Args:
        image: Загруженное изображение пользователя.
        model_id: Идентификатор доменной модели с весами адаптера.
        steps: Число шагов оптимизации латента.
        seed: Зерно инициализации шума/латента.
        progress_cb: Колбэк прогресса ``(step, total, loss)`` для стрима.

    Returns:
        Изображение-сравнение ``PIL``: слева реконструкция, справа домен.

    Raises:
        EngineUnavailable: Если движок не готов или у модели нет весов.
    """
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415
    from torchvision.utils import make_grid  # noqa: PLC0415

    proj_size = 256
    logger.info(f"Начало проекции: model_id={model_id}, steps={steps}, seed={seed}")
    with _lock:
        device = _require_ready()
        logger.info(f"Используется устройство {device}, загрузка генераторов для проекции...")
        frozen = _get_frozen(device)
        adapted = _get_adapted(model_id, device)

        target = _prepare_target(image, proj_size, device)

        torch.manual_seed(seed)
        with torch.no_grad():
            mean_latent = frozen.mean_latent(8192)  # (1, style_dim)
            noises = frozen.make_noise()
        latent = mean_latent.detach().clone()
        latent = latent.unsqueeze(1).repeat(1, frozen.n_latent, 1)
        latent.requires_grad_(True)
        for noise in noises:
            noise.requires_grad_(False)

        optimizer = torch.optim.Adam([latent], lr=0.05)

        clip_loss = _clip_perceptual(device)

        for step in range(1, steps + 1):
            optimizer.zero_grad(set_to_none=True)
            synth, _ = frozen(
                [latent], input_is_latent=True, noise=noises, randomize_noise=False
            )
            synth_small = F.interpolate(
                synth, size=proj_size, mode="area"
            )
            pixel = F.mse_loss(synth_small, target)
            perceptual = clip_loss(synth_small, target) if clip_loss else 0.0
            loss = pixel + 0.5 * perceptual
            loss.backward()
            optimizer.step()
            if progress_cb and (step % 10 == 0 or step == steps):
                progress_cb(step, steps, float(loss.detach()))

        with torch.no_grad():
            recon, _ = frozen(
                [latent], input_is_latent=True, noise=noises, randomize_noise=False
            )
            styled, _ = adapted(
                [latent], input_is_latent=True, noise=noises, randomize_noise=False
            )
            recon = (recon.clamp(-1, 1) + 1) / 2
            styled = (styled.clamp(-1, 1) + 1) / 2
            grid = make_grid(
                torch.cat([recon, styled], dim=0), nrow=2, padding=10, pad_value=1.0
            )
        logger.info("Проекция изображения завершена успешно.")
        return _to_pil(grid)


_clip_cache: dict[str, Any] = {}


def _clip_perceptual(device: "torch.device") -> Optional[Callable[[Any, Any], Any]]:
    """Возвращает перцептивный лосс на базе CLIP-энкодера изображений.

    Args:
        device: Устройство для CLIP-модели.

    Returns:
        Функция ``(pred, target) -> loss`` (косинусное расстояние в CLIP)
        или ``None``, если CLIP недоступен.
    """
    if "loss" in _clip_cache:
        return _clip_cache["loss"]
    try:
        import clip  # noqa: PLC0415
        import torch  # noqa: PLC0415
        import torch.nn.functional as F  # noqa: PLC0415
    except ImportError:
        _clip_cache["loss"] = None
        return None

    model, _ = clip.load("ViT-B/32", device=device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    mean = torch.tensor(
        (0.48145466, 0.4578275, 0.40821073), device=device
    ).view(1, 3, 1, 1)
    std = torch.tensor(
        (0.26862954, 0.26130258, 0.27577711), device=device
    ).view(1, 3, 1, 1)

    def loss_fn(pred: Any, target: Any) -> Any:
        """Косинусное расстояние эмбеддингов CLIP предсказания и цели."""
        def embed(image_tensor: Any) -> Any:
            image01 = (image_tensor + 1) / 2
            image224 = F.interpolate(
                image01, size=224, mode="bicubic", align_corners=False
            )
            feat = model.encode_image((image224 - mean) / std)
            return feat / feat.norm(dim=-1, keepdim=True)

        return (1 - (embed(pred) * embed(target)).sum(dim=-1)).mean()

    _clip_cache["loss"] = loss_fn
    return loss_fn


def image_to_png_bytes(image: "Image.Image") -> bytes:
    """Сериализует ``PIL.Image`` в PNG-байты.

    Args:
        image: Изображение.

    Returns:
        Содержимое PNG-файла.
    """
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
