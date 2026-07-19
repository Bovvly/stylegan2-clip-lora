"""Точка входа запуска веб-сервиса: ``python -m webapp``.

Читает адрес и порт из переменных окружения (``HOST``/``PORT``) и запускает
uvicorn-сервер. Управление автоперезагрузкой — через ``RELOAD=1``.
"""

from __future__ import annotations

import logging
import os


def main() -> None:
    """Запускает uvicorn-сервер с приложением ``webapp.app``."""
    import uvicorn

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(name)s | %(message)s"
    )
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    reload = os.environ.get("RELOAD", "").lower() in ("1", "true", "yes")

    uvicorn.run(
        "webapp.app:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
