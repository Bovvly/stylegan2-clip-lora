"""FastAPI-приложение веб-сервиса StyleGAN2+CLIP.

Сервер поднимается мгновенно: тяжёлые зависимости подтягиваются лениво
внутри :mod:`webapp.engine`. Эндпоинты, требующие инференса, при отсутствии
GPU/чекпоинта возвращают ``503`` с человекочитаемой причиной, а фронтенд
показывает демо-баннер и остаётся полностью навигируемым.
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.concurrency import run_in_threadpool

from stylegan_clip.presets import EXPERIMENTS, STANDARD_PRESETS, TrainingPreset

from . import engine, registry
from .config import get_settings
from .jobs import job_manager, preset_from_name
from .schemas import GenerateRequest, SaveRequest, TrainRequest

logger = logging.getLogger(__name__)

CLIP_MODEL_OPTIONS = ["ViT-B/32", "ViT-B/16", "RN50"]

PRESET_LABELS: dict[str, dict[str, str]] = {
    "light_style": {
        "label": "Лёгкая стилизация",
        "description": "Форма лица сохраняется, меняются цвет и подача. "
        "Быстрый режим для фильтров вроде аниме/Pixar.",
    },
    "surface_texture": {
        "label": "Текстуры и материалы",
        "description": "Геометрия заморожена, перерисовываются кожа и материал "
        "(зомби, статуя, фотореализм фей).",
    },
    "geometry_shift": {
        "label": "Слом геометрии",
        "description": "Размораживаются coarse-слои — можно радикально менять "
        "форму головы (2D-мультфильм, гоблины).",
    },
}


def create_app() -> FastAPI:
    """Создаёт и конфигурирует экземпляр FastAPI-приложения.

    Returns:
        Готовое приложение с зарегистрированными маршрутами и статикой.
    """
    settings = get_settings()
    app = FastAPI(title="StyleGAN2 + CLIP Studio", version="1.0.0")

    _register_api(app)

    app.mount(
        "/", StaticFiles(directory=settings.static_dir, html=True), name="static"
    )
    return app


def _register_api(app: FastAPI) -> None:
    """Регистрирует все ``/api``-маршруты на приложении.

    Args:
        app: Экземпляр FastAPI.
    """

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        """Возвращает статус движка (готовность, устройство, демо-режим)."""
        return engine.readiness()

    @app.get("/api/presets")
    def presets() -> dict[str, Any]:
        """Отдаёт стандартные пресеты, значения по умолчанию и примеры."""
        standard = {}
        for name, preset in STANDARD_PRESETS.items():
            data = asdict(preset)
            data["clip_models"] = list(data["clip_models"])
            standard[name] = {
                "label": PRESET_LABELS.get(name, {}).get("label", name),
                "description": PRESET_LABELS.get(name, {}).get("description", ""),
                "preset": data,
            }
        examples = [
            {
                "key": key,
                "title": config.comment,
                "target_prompt": config.target_prompt,
                "negative_prompt": config.negative_prompt,
                "preset_name": _preset_name_of(config.preset),
            }
            for key, config in EXPERIMENTS.items()
        ]
        defaults = asdict(TrainingPreset())
        defaults["clip_models"] = list(defaults["clip_models"])
        return {
            "standard": standard,
            "defaults": defaults,
            "clip_options": CLIP_MODEL_OPTIONS,
            "examples": examples,
        }

    @app.get("/api/models")
    def models() -> dict[str, Any]:
        """Возвращает список всех моделей галереи."""
        return {"models": registry.list_models(), "base_id": engine.BASE_MODEL_ID}

    @app.get("/api/models/{model_id}/preview")
    def model_preview(model_id: str) -> Response:
        """Отдаёт превью-изображение модели."""
        path = registry.preview_path(model_id)
        if path is None:
            raise HTTPException(status_code=404, detail="Превью не найдено")
        return FileResponse(path)

    @app.get("/api/models/{model_id}/download")
    def model_download(model_id: str) -> Response:
        """Отдаёт файл весов адаптера модели для скачивания."""
        path = registry.weights_path(model_id)
        if path is None:
            raise HTTPException(
                status_code=404,
                detail="У этой модели нет приложенных весов (витрина/демо).",
            )
        return FileResponse(
            path, media_type="application/octet-stream", filename=f"{model_id}.pt"
        )

    @app.post("/api/generate")
    def generate(request: GenerateRequest) -> Response:
        """Генерирует изображение выбранной моделью."""
        try:
            image = engine.generate(
                model_id=request.model_id,
                seed=request.seed,
                truncation=request.truncation,
                batch=request.batch,
                compare=request.compare,
            )
        except engine.EngineUnavailable as exc:
            return _unavailable(str(exc))
        return Response(engine.image_to_png_bytes(image), media_type="image/png")

    @app.post("/api/project")
    async def project(
        file: UploadFile = File(...),
        model_id: str = Form(...),
        steps: int = Form(220),
        seed: int = Form(0),
    ) -> Response:
        """Проецирует загруженное фото в выбранный домен (GAN-инверсия)."""
        settings = get_settings()
        payload = await file.read()
        limit = settings.max_upload_mb * 1024 * 1024
        if len(payload) > limit:
            raise HTTPException(
                status_code=413,
                detail=f"Файл больше {settings.max_upload_mb} МБ.",
            )
        try:
            from PIL import Image, UnidentifiedImageError  # noqa: PLC0415
            import io  # noqa: PLC0415

            try:
                image = Image.open(io.BytesIO(payload))
                image.load()
            except UnidentifiedImageError as exc:
                raise HTTPException(
                    status_code=400, detail="Не удалось прочитать изображение."
                ) from exc
            logger.info(f"Получен запрос на проекцию для модели {model_id}, размер файла: {len(payload)} байт")
            result = await run_in_threadpool(
                engine.project_image,
                image=image,
                model_id=model_id,
                steps=max(20, min(steps, 600)),
                seed=seed,
            )
        except engine.EngineUnavailable as exc:
            return _unavailable(str(exc))
        return Response(engine.image_to_png_bytes(result), media_type="image/png")

    @app.post("/api/train")
    def train(request: TrainRequest) -> dict[str, Any]:
        """Запускает обучение нового домена (реальное или симуляцию)."""
        preset = request.preset or preset_from_name("light_style")
        job = job_manager.create(
            title=request.title,
            domain=request.domain,
            target_prompt=request.target_prompt,
            negative_prompt=request.negative_prompt,
            preset=preset,
            seed=request.seed,
        )
        return job.public_dict()

    @app.get("/api/train/{job_id}")
    def train_status(job_id: str) -> dict[str, Any]:
        """Возвращает текущее состояние задачи обучения."""
        job = job_manager.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Задача не найдена")
        return job.public_dict()

    @app.get("/api/train/{job_id}/preview")
    def train_preview(job_id: str) -> Response:
        """Отдаёт последнее превью задачи обучения."""
        path = job_manager.preview_path(job_id)
        if path is None:
            raise HTTPException(status_code=404, detail="Превью ещё не готово")
        return FileResponse(path, headers={"Cache-Control": "no-store"})

    @app.post("/api/train/{job_id}/cancel")
    def train_cancel(job_id: str) -> dict[str, Any]:
        """Запрашивает отмену задачи обучения."""
        if not job_manager.cancel(job_id):
            raise HTTPException(status_code=404, detail="Задача не найдена")
        return {"ok": True}

    @app.post("/api/train/{job_id}/save")
    def train_save(job_id: str, request: SaveRequest) -> dict[str, Any]:
        """Сохраняет результат задачи обучения в галерею."""
        try:
            meta = job_manager.save_to_gallery(
                job_id, title=request.title, domain=request.domain
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"model": meta}


def _unavailable(reason: str) -> JSONResponse:
    """Формирует ответ ``503`` о недоступности инференса.

    Args:
        reason: Человекочитаемая причина.

    Returns:
        JSON-ответ со статусом 503 и флагом ``demo``.
    """
    return JSONResponse(
        status_code=503, content={"detail": reason, "demo": True}
    )


def _preset_name_of(preset: TrainingPreset) -> Optional[str]:
    """Определяет имя стандартного пресета, ближайшего к данному.

    Args:
        preset: Пресет эксперимента.

    Returns:
        Имя стандартного пресета по признаку режима или ``None``.
    """
    if preset.unfreeze_coarse:
        return "geometry_shift"
    if preset.use_blur:
        return "surface_texture"
    return "light_style"


app = create_app()
