"""Pydantic-схемы запросов веб-API."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    """Параметры генерации лиц выбранной моделью.

    Attributes:
        model_id: Идентификатор модели галереи (или ``__base__``).
        seed: Зерно латентов.
        truncation: Коэффициент truncation trick.
        batch: Число генерируемых лиц.
        compare: Режим сравнения «оригинал vs домен».
    """

    model_id: str
    seed: int = 42
    truncation: float = Field(default=0.7, ge=0.0, le=1.0)
    batch: int = Field(default=1, ge=1, le=6)
    compare: bool = True


class TrainRequest(BaseModel):
    """Параметры запуска обучения нового домена.

    Attributes:
        title: Название будущей модели.
        domain: Категория домена (для галереи).
        target_prompt: Целевой текстовый промпт.
        negative_prompt: Негативный промпт.
        preset: Словарь полей ``TrainingPreset``.
        seed: Зерно случайности (или ``None``).
    """

    title: str = Field(min_length=1, max_length=80)
    domain: str = Field(default="Пользовательский", max_length=40)
    target_prompt: str = Field(min_length=3)
    negative_prompt: str = ""
    preset: dict[str, Any] = Field(default_factory=dict)
    seed: Optional[int] = None


class SaveRequest(BaseModel):
    """Параметры сохранения обученной модели в галерею.

    Attributes:
        title: Переопределение названия (опционально).
        domain: Переопределение категории (опционально).
    """

    title: Optional[str] = None
    domain: Optional[str] = None
