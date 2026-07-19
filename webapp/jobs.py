"""Менеджер задач обучения доменных адаптеров.

Каждая задача запускается в фоновом потоке и публикует живой прогресс:
номер шага, историю лосса, поток логов и версию последнего превью. В режиме
реального обучения вызывается :func:`stylegan_clip.train_domain`, а прогресс
снимается через обработчик логов и файлы превью, которые пишет цикл обучения.
Если движок не готов (нет GPU/чекпоинта) либо включён демо-режим, задача
переключается на симуляцию — прогресс и превью имитируются, чтобы весь UX
вкладки «Обучение» был воспроизводим без тяжёлого железа.
"""

from __future__ import annotations

import logging
import math
import random
import re
import shutil
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from stylegan_clip.presets import STANDARD_PRESETS, TrainingPreset

from . import engine, registry
from .config import get_settings

logger = logging.getLogger(__name__)

_STEP_RE = re.compile(r"Шаг\s+(\d+)/(\d+)\s+\|\s+loss=([\d.]+)")
_MAX_LOG_LINES = 200
_MAX_LOSS_POINTS = 400
_DEMO_TICKS = 44
_DEMO_TICK_SECONDS = 0.35
_DEMO_PREVIEW_ASSETS = (
    "anime_3clip_0250.jpg",
    "anime_3clip_0700.jpg",
    "goblins_3clip_0700.jpg",
    "winx_texture_mode_0700.jpg",
)


def _now_iso() -> str:
    """Возвращает текущую метку времени в ISO 8601 (UTC).

    Returns:
        Строка вида ``2026-07-19T10:20:30+00:00``.
    """
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class TrainingJob:
    """Состояние одной задачи обучения.

    Attributes:
        job_id: Идентификатор задачи.
        title: Название будущей модели.
        domain: Категория домена.
        target_prompt: Целевой промпт.
        negative_prompt: Негативный промпт.
        preset: Пресет обучения (словарь полей ``TrainingPreset``).
        seed: Зерно случайности (или ``None``).
        demo: Признак симуляции вместо реального обучения.
        status: ``queued`` | ``running`` | ``done`` | ``error`` | ``cancelled``.
        current_step: Текущий шаг обучения.
        total_steps: Всего шагов.
        loss_history: История значений лосса.
        log_lines: Хвост лога обучения.
        preview_version: Счётчик обновлений превью (для поллинга фронтендом).
        error: Текст ошибки при ``status == "error"``.
        model_id: Идентификатор сохранённой модели (после сохранения).
        created: Метка времени создания.
        finished: Метка времени завершения.
    """

    job_id: str
    title: str
    domain: str
    target_prompt: str
    negative_prompt: str
    preset: dict[str, Any]
    seed: Optional[int]
    demo: bool
    status: str = "queued"
    current_step: int = 0
    total_steps: int = 0
    loss_history: list[dict[str, float]] = field(default_factory=list)
    log_lines: list[str] = field(default_factory=list)
    preview_version: int = 0
    error: Optional[str] = None
    model_id: Optional[str] = None
    created: str = field(default_factory=_now_iso)
    finished: Optional[str] = None
    stop_event: threading.Event = field(default_factory=threading.Event, repr=False)

    @property
    def percent(self) -> int:
        """Прогресс обучения в процентах.

        Returns:
            Целое число в диапазоне [0, 100].
        """
        if self.total_steps <= 0:
            return 0
        return min(100, round(100 * self.current_step / self.total_steps))

    def public_dict(self) -> dict[str, Any]:
        """Готовит представление задачи для API (без внутренних объектов).

        Returns:
            Словарь состояния задачи, безопасный для сериализации в JSON.
            Внутренние поля (например, ``stop_event``) исключены.
        """
        return {
            "job_id": self.job_id,
            "title": self.title,
            "domain": self.domain,
            "target_prompt": self.target_prompt,
            "negative_prompt": self.negative_prompt,
            "preset": self.preset,
            "seed": self.seed,
            "demo": self.demo,
            "status": self.status,
            "current_step": self.current_step,
            "total_steps": self.total_steps,
            "loss_history": list(self.loss_history),
            "log_lines": list(self.log_lines),
            "preview_version": self.preview_version,
            "error": self.error,
            "model_id": self.model_id,
            "created": self.created,
            "finished": self.finished,
            "percent": self.percent,
        }


class JobManager:
    """Хранит задачи обучения и управляет их фоновым исполнением."""

    def __init__(self) -> None:
        self._jobs: dict[str, TrainingJob] = {}
        self._lock = threading.Lock()
        self._counter = 0

    def _job_dir(self, job_id: str) -> Path:
        """Возвращает рабочую директорию задачи.

        Args:
            job_id: Идентификатор задачи.

        Returns:
            Путь к директории задачи внутри ``webapp_data``.
        """
        path = get_settings().data_dir / "jobs" / job_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def preview_path(self, job_id: str) -> Optional[Path]:
        """Путь к последнему превью задачи.

        Args:
            job_id: Идентификатор задачи.

        Returns:
            Путь к файлу превью или ``None``.
        """
        path = self._job_dir(job_id) / "preview.png"
        return path if path.exists() else None

    def _build_preset(self, preset: dict[str, Any]) -> TrainingPreset:
        """Собирает :class:`TrainingPreset` из словаря формы обучения.

        Неизвестные ключи игнорируются, ``clip_models`` приводится к кортежу.

        Args:
            preset: Словарь параметров пресета из запроса.

        Returns:
            Экземпляр пресета обучения.
        """
        defaults = asdict(TrainingPreset())
        clean = {k: v for k, v in preset.items() if k in defaults}
        if "clip_models" in clean:
            clean["clip_models"] = tuple(clean["clip_models"])
        merged = {**defaults, **clean}
        merged["clip_models"] = tuple(merged["clip_models"])
        return TrainingPreset(**merged)

    def create(
        self,
        title: str,
        domain: str,
        target_prompt: str,
        negative_prompt: str,
        preset: dict[str, Any],
        seed: Optional[int],
    ) -> TrainingJob:
        """Создаёт задачу обучения и запускает её в фоновом потоке.

        Args:
            title: Название модели.
            domain: Категория домена.
            target_prompt: Целевой промпт.
            negative_prompt: Негативный промпт.
            preset: Словарь параметров пресета.
            seed: Зерно случайности.

        Returns:
            Созданная задача (уже запущенная).
        """
        demo = engine.readiness()["demo"]
        with self._lock:
            self._counter += 1
            job_id = f"job-{self._counter:04d}"
            job = TrainingJob(
                job_id=job_id,
                title=title.strip() or "Новый домен",
                domain=domain.strip(),
                target_prompt=target_prompt.strip(),
                negative_prompt=negative_prompt.strip(),
                preset=preset,
                seed=seed,
                demo=demo,
                total_steps=int(preset.get("iterations", 300)),
            )
            self._jobs[job_id] = job

        target = self._run_demo if demo else self._run_real
        thread = threading.Thread(target=target, args=(job,), daemon=True)
        thread.start()
        return job

    def get(self, job_id: str) -> Optional[TrainingJob]:
        """Возвращает задачу по идентификатору.

        Args:
            job_id: Идентификатор задачи.

        Returns:
            Задача или ``None``.
        """
        return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> bool:
        """Запрашивает отмену задачи (поддерживается в демо-режиме).

        Args:
            job_id: Идентификатор задачи.

        Returns:
            ``True``, если задача существует и запрос принят.
        """
        job = self._jobs.get(job_id)
        if job is None:
            return False
        job.stop_event.set()
        return True

    def _append_log(self, job: TrainingJob, line: str) -> None:
        """Добавляет строку в лог задачи с ограничением длины.

        Args:
            job: Задача.
            line: Строка лога.
        """
        job.log_lines.append(line)
        if len(job.log_lines) > _MAX_LOG_LINES:
            del job.log_lines[: len(job.log_lines) - _MAX_LOG_LINES]

    def _record_loss(self, job: TrainingJob, step: int, loss: float) -> None:
        """Фиксирует точку лосса с прореживанием истории.

        Args:
            job: Задача.
            step: Номер шага.
            loss: Значение лосса.
        """
        job.loss_history.append({"step": step, "loss": round(loss, 4)})
        if len(job.loss_history) > _MAX_LOSS_POINTS:
            job.loss_history = job.loss_history[-_MAX_LOSS_POINTS:]

    # -- Реальное обучение -------------------------------------------------

    def _run_real(self, job: TrainingJob) -> None:
        """Выполняет реальное обучение адаптера через ``train_domain``.

        Args:
            job: Задача обучения.
        """
        job.status = "running"
        job_dir = self._job_dir(job.job_id)
        samples_dir = job_dir / "samples"
        adapter_path = job_dir / "adapter.pt"
        handler = _ProgressLogHandler(self, job, samples_dir)
        train_logger = logging.getLogger("stylegan_clip.training")
        train_logger.addHandler(handler)
        try:
            from stylegan_clip import train_domain  # noqa: PLC0415

            preset = self._build_preset(job.preset)
            job.total_steps = preset.iterations
            self._append_log(job, "Инициализация генератора и CLIP-лоссов…")
            train_domain(
                target_prompt=job.target_prompt,
                negative_prompt=job.negative_prompt,
                preset=preset,
                ckpt_path=get_settings().base_ckpt,
                output_dir=samples_dir,
                adapter_path=adapter_path,
                sample_every=max(10, preset.iterations // 20),
                seed=job.seed,
            )
            job.current_step = job.total_steps
            self._append_log(job, "Обучение завершено, адаптер сохранён.")
            job.status = "done"
        except Exception as exc:  # noqa: BLE001 - показываем причину пользователю
            logger.exception("Ошибка обучения %s", job.job_id)
            job.status = "error"
            job.error = str(exc)
            self._append_log(job, f"Ошибка: {exc}")
        finally:
            train_logger.removeHandler(handler)
            job.finished = _now_iso()

    # -- Демо-симуляция ----------------------------------------------------

    def _run_demo(self, job: TrainingJob) -> None:
        """Симулирует обучение: имитирует прогресс, лосс и превью.

        Args:
            job: Задача обучения.
        """
        job.status = "running"
        job_dir = self._job_dir(job.job_id)
        assets_dir = get_settings().assets_dir
        available = [a for a in _DEMO_PREVIEW_ASSETS if (assets_dir / a).exists()]
        self._append_log(
            job, "Демо-режим: GPU/чекпоинт недоступны, обучение симулируется."
        )
        self._append_log(job, f"Целевой домен: {job.target_prompt[:80]}")

        total = job.total_steps or 300
        start_loss = 1.4
        for tick in range(1, _DEMO_TICKS + 1):
            if job.stop_event.is_set():
                job.status = "cancelled"
                self._append_log(job, "Обучение отменено пользователем.")
                job.finished = _now_iso()
                return
            progress = tick / _DEMO_TICKS
            job.current_step = round(progress * total)
            loss = start_loss * math.exp(-2.6 * progress) + 0.08
            loss += random.uniform(-0.02, 0.02)
            self._record_loss(job, job.current_step, max(0.05, loss))
            if tick % 6 == 0 or tick == _DEMO_TICKS:
                self._append_log(
                    job,
                    f"Шаг {job.current_step:04d}/{total} | loss={loss:.4f} (демо)",
                )
                if available:
                    asset = available[min(tick // 6, len(available) - 1)]
                    shutil.copyfile(assets_dir / asset, job_dir / "preview.png")
                    job.preview_version += 1
            time.sleep(_DEMO_TICK_SECONDS)

        job.current_step = total
        job.status = "done"
        job.finished = _now_iso()
        self._append_log(job, "Симуляция завершена. Можно сохранить модель в галерею.")

    # -- Сохранение результата --------------------------------------------

    def save_to_gallery(
        self, job_id: str, title: Optional[str] = None, domain: Optional[str] = None
    ) -> dict[str, Any]:
        """Сохраняет результат завершённой задачи в галерею.

        Копирует финальное превью и (в реальном режиме) веса адаптера в
        директорию галереи и регистрирует модель в реестре.

        Args:
            job_id: Идентификатор задачи.
            title: Переопределение названия модели (опционально).
            domain: Переопределение категории домена (опционально).

        Returns:
            Метаданные зарегистрированной модели.

        Raises:
            ValueError: Если задача не найдена или не завершена успешно.
        """
        job = self._jobs.get(job_id)
        if job is None:
            raise ValueError("Задача не найдена.")
        if job.status != "done":
            raise ValueError("Задача ещё не завершена успешно.")

        final_title = (title or job.title).strip() or job.title
        model_id = registry.unique_model_id(final_title)
        settings = get_settings()
        model_dir = settings.gallery_dir / model_id
        model_dir.mkdir(parents=True, exist_ok=True)

        job_dir = self._job_dir(job_id)
        preview_src = job_dir / "preview.png"
        if preview_src.exists():
            shutil.copyfile(preview_src, model_dir / "preview.jpg")

        adapter_src = job_dir / "adapter.pt"
        if adapter_src.exists():
            shutil.copyfile(adapter_src, model_dir / "adapter.pt")

        meta = registry.register_trained(
            model_id=model_id,
            title=final_title,
            domain=domain or job.domain,
            target_prompt=job.target_prompt,
            negative_prompt=job.negative_prompt,
            preset=self._build_preset(job.preset),
            created=_now_iso(),
            seed=job.seed,
            demo=job.demo,
        )
        job.model_id = model_id
        engine.invalidate()
        return meta


class _ProgressLogHandler(logging.Handler):
    """Обработчик логов обучения: снимает прогресс и обновляет превью.

    Args:
        manager: Менеджер задач (для записи лосса и лога).
        job: Отслеживаемая задача.
        samples_dir: Директория, куда цикл обучения пишет превью-сетки.
    """

    def __init__(
        self, manager: JobManager, job: TrainingJob, samples_dir: Path
    ) -> None:
        super().__init__()
        self._manager = manager
        self._job = job
        self._samples_dir = samples_dir

    def emit(self, record: logging.LogRecord) -> None:
        """Обрабатывает запись лога обучения.

        Args:
            record: Запись лога от ``stylegan_clip.training``.
        """
        message = record.getMessage()
        self._manager._append_log(self._job, message)
        match = _STEP_RE.search(message)
        if not match:
            return
        step, total, loss = int(match[1]), int(match[2]), float(match[3])
        self._job.current_step = step
        self._job.total_steps = total
        self._manager._record_loss(self._job, step, loss)
        self._update_preview()

    def _update_preview(self) -> None:
        """Копирует свежайшую превью-сетку обучения в файл превью задачи."""
        if not self._samples_dir.exists():
            return
        samples = sorted(self._samples_dir.glob("step_*.png"))
        if not samples:
            return
        preview = self._samples_dir.parent / "preview.png"
        try:
            shutil.copyfile(samples[-1], preview)
            self._job.preview_version += 1
        except OSError:
            logger.warning("Не удалось обновить превью задачи %s", self._job.job_id)


job_manager = JobManager()


def preset_from_name(name: str) -> dict[str, Any]:
    """Возвращает словарь стандартного пресета по имени.

    Args:
        name: Имя пресета из ``STANDARD_PRESETS``.

    Returns:
        Словарь полей пресета (по умолчанию ``light_style``).
    """
    preset = STANDARD_PRESETS.get(name, STANDARD_PRESETS["light_style"])
    data = asdict(preset)
    data["clip_models"] = list(data["clip_models"])
    return data
