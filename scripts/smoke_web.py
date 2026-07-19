"""Смоук-тест веб-сервиса в демо-режиме (без ``torch``).

Проверяет, что приложение поднимается и ключевые ``/api``-эндпоинты
отвечают корректно, а тяжёлый инференс честно отдаёт ``503`` с флагом демо.
Используется в CI, где ML-зависимости не устанавливаются.

Запуск:
    STYLEGAN_CLIP_DEMO=1 python scripts/smoke_web.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from webapp.app import create_app  # noqa: E402


def main() -> None:
    """Прогоняет базовые проверки API и завершает процесс с кодом 0/1."""
    client = TestClient(create_app())

    status = client.get("/api/status").json()
    assert "ready" in status and "demo" in status, status
    print(f"[ok] /api/status → demo={status['demo']}, torch={status['torch']}")

    presets = client.get("/api/presets").json()
    assert set(presets["standard"]) >= {"light_style", "surface_texture", "geometry_shift"}
    print(f"[ok] /api/presets → {len(presets['standard'])} пресета, "
          f"{len(presets['examples'])} примеров")

    models = client.get("/api/models").json()["models"]
    assert len(models) >= 1, "галерея пуста"
    print(f"[ok] /api/models → {len(models)} моделей")

    first = models[0]["id"]
    assert client.get(f"/api/models/{first}/preview").status_code in (200, 404)
    print(f"[ok] /api/models/{first}/preview")

    gen = client.post("/api/generate", json={"model_id": first})
    assert gen.status_code in (200, 503), gen.status_code
    print(f"[ok] /api/generate → {gen.status_code}")

    # Полный цикл обучения в демо-режиме.
    job = client.post("/api/train", json={
        "title": "CI Smoke Domain",
        "target_prompt": "a portrait in test smoke style",
        "preset": presets["standard"]["light_style"]["preset"],
    }).json()
    job_id = job["job_id"]
    print(f"[ok] /api/train → {job_id} (demo={job['demo']})")

    for _ in range(120):
        job = client.get(f"/api/train/{job_id}").json()
        if job["status"] in ("done", "error", "cancelled"):
            break
        time.sleep(0.25)
    assert job["status"] == "done", f"обучение не завершилось: {job['status']}"
    assert job["loss_history"], "нет истории лосса"
    print(f"[ok] обучение завершено: {job['current_step']}/{job['total_steps']} шагов, "
          f"{len(job['loss_history'])} точек лосса")

    saved = client.post(f"/api/train/{job_id}/save", json={}).json()
    assert "model" in saved, saved
    print(f"[ok] сохранено в галерею: {saved['model']['id']}")

    print("\nСмоук-тест пройден ✔")


if __name__ == "__main__":
    main()
