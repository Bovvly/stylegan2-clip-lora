"""Витринные модели галереи, собранные из результатов исследования.

Каждая витринная запись ссылается на готовое изображение-сравнение из
``assets/`` и на воспроизводимый эксперимент из
:data:`stylegan_clip.presets.EXPERIMENTS`, откуда берутся промпты и пресет.
Витринные модели не содержат скачиваемых весов — они демонстрируют домены и
их параметры, служат превью в галерее и наполняют интерфейс «из коробки».
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ShowcaseModel:
    """Описание витринной модели галереи.

    Attributes:
        model_id: Стабильный идентификатор записи.
        title: Отображаемое имя домена.
        domain: Короткая категория (аниме, фэнтези, 2D и т.д.).
        experiment: Ключ эксперимента в ``EXPERIMENTS`` — источник промптов
            и пресета.
        asset: Имя файла-превью в директории ``assets/``.
        tagline: Одна строка с сутью результата для карточки.
        adapter: Имя файла чекпоинта адаптера в директории ``assets/`` —
            самодостаточный ``.pt`` (пресет + веса), сохранённый
            :func:`stylegan_clip.save_adapter`. ``None``, если для витринной
            записи реальные веса не приложены (только сравнительное фото).
    """

    model_id: str
    title: str
    domain: str
    experiment: str
    asset: str
    tagline: str
    adapter: Optional[str] = None


SHOWCASE_MODELS: tuple[ShowcaseModel, ...] = (
    ShowcaseModel(
        model_id="anime-3clip",
        title="Аниме",
        domain="Стилизация",
        experiment="anime_3clip",
        asset="anime_3clip_0700.jpg",
        tagline="Мягкая аниме-стилизация, ансамбль из 3 CLIP-моделей.",
    ),
    ShowcaseModel(
        model_id="goblin-3clip",
        title="Гоблины",
        domain="Dark fantasy",
        experiment="goblin_3clip",
        asset="goblins_3clip_0700.jpg",
        tagline="Слом геометрии в дарк-фэнтези, ансамбль подавляет артефакты.",
    ),
    ShowcaseModel(
        model_id="goblin-1clip",
        title="Гоблины (1 CLIP)",
        domain="Dark fantasy",
        experiment="goblin_1clip",
        asset="goblins_1clip_0700.jpg",
        tagline="Одиночный CLIP: выразительнее, но с адверсариальным шумом.",
    ),
    ShowcaseModel(
        model_id="winx-texture",
        title="Феи (фотореализм)",
        domain="Текстуры",
        experiment="winx_texture",
        asset="winx_texture_mode_0700.jpg",
        tagline="Текстурный режим: форма лица заморожена, меняется материал.",
    ),
    ShowcaseModel(
        model_id="winx-2d-geometry",
        title="Феи (2D-мультфильм)",
        domain="2D-анимация",
        experiment="winx_2d_geometry",
        asset="winx_geometry_mode_0700.jpg",
        tagline="Полный слом геометрии в сторону 2D cel-shading.",
    ),
    ShowcaseModel(
        model_id="winx-2d-high-identity",
        title="Феи (2D, +identity)",
        domain="2D-анимация",
        experiment="winx_2d_high_identity",
        asset="winx_geometry_high_identity.jpg",
        tagline="Тот же 2D-домен с повышенным identity-лоссом — лица сохранены.",
        adapter="adapter-winx.pt",
    ),
    ShowcaseModel(
        model_id="anime-best",
        title="Аниме (улучшенный)",
        domain="Стилизация",
        experiment="anime_best",
        asset="anime_3clip_0700.jpg",
        tagline="Финальный аниме-пресет: средняя ёмкость LoRA, 2-CLIP для резкости стиля.",
        adapter="adapter-anime.pt",
    ),
)
