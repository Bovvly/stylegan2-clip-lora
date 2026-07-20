"""Пресеты обучения и конфигурации воспроизводимых экспериментов.

Пресет описывает «уровень вмешательства» в генератор: какие группы слоёв
адаптируются, с какими рангами LoRA, с какими весами лоссов и как долго.
Выделено три базовых архетипа задач (см. отчёт REPORT.md):

1. ``geometry_shift`` — слом геометрии лица (2D-мультяшные домены, гоблины);
2. ``surface_texture`` — перерисовка текстур и материалов при замороженной
   форме (зомби, статуи, живопись);
3. ``light_style`` — лёгкая стилизация/ретушь (Pixar, аниме-фильтр).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional


@dataclass
class TrainingPreset:
    """Полная конфигурация одного запуска доменной адаптации.

    Attributes:
        unfreeze_coarse: Полностью размораживать веса coarse-блоков
            (``conv1``, ``convs.0``–``convs.3``, разрешения 4–16px) вместо
            LoRA. Необходимо для доменов со сломом геометрии: низкоранговой
            добавки не хватает, чтобы физически deform-ить форму головы.
        lr_base: Скорость обучения размороженных базовых весов. Используется
            только при ``unfreeze_coarse=True``; держится отдельно от
            ``lr_lora``, чтобы деформация шла медленно и без шумовых
            артефактов.
        lr_lora: Скорость обучения LoRA-матриц A/B.
        coarse_rank: Ранг LoRA для coarse-слоёв (разрешения 4–32px,
            ``conv1``, ``convs.0``–``convs.5``). Отвечают за геометрию
            и крупные пропорции.
        middle_rank: Ранг LoRA для middle-слоёв (``convs.6``–``convs.7``,
            разрешения 64px). Отвечают за черты лица и крупные детали.
        fine_rank: Ранг LoRA для fine-слоёв (``convs.8``–``convs.15``,
            разрешения 128–1024px). Отвечают за микротекстуру и материалы.
        rgb_rank: Ранг LoRA для ``to_rgb``-слоёв, задающих итоговую
            цветопередачу. Ранг 0 отключает адаптацию группы.
        train_mapping_head: Обучать последний слой mapping-сети (баг-фикс
            стиля «в лоб» из базового эксперимента V1; в финальных пресетах
            выключено — mapping полностью заморожен).
        lr_mapping: Скорость обучения головы mapping-сети
            (при ``train_mapping_head=True``).
        lambda_dir: Вес направленного CLIP-лосса: косинус между сдвигом
            эмбеддингов картинок (адаптированная − исходная) и сдвигом
            текстов (target − source). Основной обучающий сигнал,
            устойчив к mode collapse.
        lambda_glob: Вес глобального CLIP-лосса (близость картинки к
            target-промпту напрямую). Большие значения ведут к mode
            collapse, поэтому держится малым (0–0.05).
        lambda_id: Вес identity-лосса (близость CLIP-эмбеддингов
            адаптированной и исходной картинок). Контролирует сохранение
            личности; при обезличивании домена поднимается.
        lambda_neg: Вес негативного лосса — ReLU-обрезанный косинус с
            эмбеддингом негативного промпта. Отталкивает генератор от
            адверсариальных шумовых текстур и нежелательных стилей.
        lambda_tv: Вес total-variation-регуляризатора на картинке.
            Сглаживает высокочастотный шум; большие значения дают «мыло».
        use_blur: Добавлять RandomGaussianBlur в аугментации перед CLIP.
            Мешает генератору «взламывать» CLIP микротекстурной сеткой.
        crop_scale_min: Нижняя граница масштаба RandomResizedCrop
            аугментации. Меньшее значение (0.65) заставляет CLIP смотреть
            и на крупные фрагменты — полезно в связке с ансамблем.
        clip_models: Имена CLIP-моделей для лосса. Одна модель — быстрый
            режим; ансамбль из трёх усредняет лосс и подавляет
            адверсариальные артефакты, но сглаживает стиль.
        num_augs: Число аугментированных копий каждой картинки, по которым
            усредняется CLIP-эмбеддинг.
        iterations: Число итераций обучения (шагов генерации батча).
        batch_size: Размер батча латентов на итерацию.
        grad_accum_steps: Шагов аккумуляции градиента; эффективный батч —
            ``batch_size * grad_accum_steps``.
        use_scheduler: Включить CosineAnnealingLR по шагам оптимизатора.
        source_prompt: Текстовое описание исходного домена (FFHQ-лица),
            от которого считается CLIP-направление.
        focus_foreground: Включить фокусировку адаптации на переднем плане
            (лицо+волосы). Вход CLIP композитится на нейтральный серый по
            фиксированной маске, поэтому CLIP физически не видит фон и не
            может его «взламывать». Универсально для любого домена — CLIP
            чаще всего атакует именно несфокусированный фон FFHQ.
        lambda_bg: Вес фонового лосса, дожимающего остаточный дрейф фона
            (веса свёрток «протекают» в фон даже при маскировании CLIP).
            0 отключает фоновый лосс.
        bg_target: Что делать с фоном вне маски: ``"preserve"`` — держать
            равным выходу замороженного генератора (сохранить оригинал);
            ``"flatten"`` — схлопнуть фон к его собственному среднему цвету
            (плоский, домен-агностичный фон).
        mask_center_x: Центр эллиптической маски переднего плана по X (доля
            ширины). FFHQ выровнен, поэтому маска фиксированная.
        mask_center_y: Центр маски по Y (доля высоты); лицо FFHQ чуть выше
            геометрического центра кадра.
        mask_radius_x: Полуось маски по X (доля ширины).
        mask_radius_y: Полуось маски по Y (доля высоты).
        mask_softness: Мягкость края маски (ширина сигмоидного перехода);
            0 даёт жёсткую границу.
    """

    unfreeze_coarse: bool = False
    lr_base: float = 1e-4
    lr_lora: float = 1e-3

    coarse_rank: int = 64
    middle_rank: int = 64
    fine_rank: int = 32
    rgb_rank: int = 16

    train_mapping_head: bool = False
    lr_mapping: float = 1e-4

    lambda_dir: float = 1.0
    lambda_glob: float = 0.05
    lambda_id: float = 0.1
    lambda_neg: float = 0.15
    lambda_tv: float = 0.0

    use_blur: bool = False
    crop_scale_min: float = 0.8
    clip_models: tuple[str, ...] = ("ViT-B/32",)
    num_augs: int = 4

    iterations: int = 300
    batch_size: int = 2
    grad_accum_steps: int = 4
    use_scheduler: bool = False

    source_prompt: str = "a high resolution photograph of a human head, realistic face"

    focus_foreground: bool = False
    lambda_bg: float = 0.0
    bg_target: str = "preserve"

    mask_center_x: float = 0.5
    mask_center_y: float = 0.48
    mask_radius_x: float = 0.46
    mask_radius_y: float = 0.60
    mask_softness: float = 0.10


STANDARD_PRESETS: dict[str, TrainingPreset] = {
    "geometry_shift": TrainingPreset(
        unfreeze_coarse=True,
        lr_base=2e-3,
        lr_lora=1.5e-3,
        coarse_rank=64,
        middle_rank=512,
        fine_rank=256,
        rgb_rank=256,
        lambda_dir=2.0,
        lambda_glob=0.05,
        lambda_id=0.03,
        lambda_neg=0.8,
        lambda_tv=0.0,
        use_blur=False,
        iterations=700,
    ),
    "surface_texture": TrainingPreset(
        unfreeze_coarse=False,
        lr_lora=1e-3,
        coarse_rank=8,
        middle_rank=64,
        fine_rank=256,
        rgb_rank=256,
        lambda_dir=1.0,
        lambda_glob=0.0,
        lambda_id=0.1,
        lambda_neg=0.15,
        lambda_tv=0.0,
        use_blur=True,
        iterations=700,
    ),
    "light_style": TrainingPreset(
        unfreeze_coarse=False,
        lr_lora=1.5e-3,
        coarse_rank=64,
        middle_rank=64,
        fine_rank=32,
        rgb_rank=16,
        lambda_dir=1.5,
        lambda_glob=0.05,
        lambda_id=0.02,
        lambda_neg=0.2,
        lambda_tv=1e-5,
        use_blur=False,
        iterations=300,
    ),
}


@dataclass
class ExperimentConfig:
    """Конфигурация воспроизводимого эксперимента из отчёта.

    Attributes:
        target_prompt: Текстовое описание целевого домена.
        negative_prompt: Негативный промпт (пустая строка — не используется).
        preset: Полный пресет обучения.
        comment: Краткое назначение эксперимента для ``--list``.
    """

    target_prompt: str
    negative_prompt: str
    preset: TrainingPreset
    comment: str = ""


def _p(name: str, **overrides) -> TrainingPreset:
    """Возвращает копию стандартного пресета с переопределёнными полями.

    Args:
        name: Ключ пресета в ``STANDARD_PRESETS``.
        **overrides: Поля ``TrainingPreset``, которые нужно заменить.
    """
    return replace(STANDARD_PRESETS[name], **overrides)


CLIP_ENSEMBLE: tuple[str, ...] = ("ViT-B/32", "ViT-B/16", "RN50")

EXPERIMENTS: dict[str, ExperimentConfig] = {
    "unicorn_baseline_v1": ExperimentConfig(
        target_prompt=(
            "a highly detailed 2D vector cartoon drawing of a My Little Pony "
            "style unicorn, Friendship is Magic style, show accurate, crisp "
            "lines, large expressive eyes, flowing mane, flat vibrant colors"
        ),
        negative_prompt=(
            "3D, CGI, voxel, rendering, realistic horse anatomy, blurry, "
            "photorealistic, photography, soft shading, heavy gradients, "
            "messy lines, realistic proportions, human anatomy"
        ),
        preset=TrainingPreset(
            coarse_rank=16,
            middle_rank=16,
            fine_rank=16,
            rgb_rank=16,
            train_mapping_head=True,
            lr_lora=1e-3,
            lr_mapping=1e-4,
            lambda_dir=1.0,
            lambda_glob=0.05,
            lambda_id=1e-4,
            lambda_neg=0.3,
            iterations=250,
            grad_accum_steps=1,
        ),
        comment="Бейзлайн V1: равномерная LoRA (rank 16) + обучаемая голова mapping",
    ),
    "goblin_1clip": ExperimentConfig(
        target_prompt=(
            "a highly detailed dark fantasy portrait of a sinister goblin "
            "head, Dungeons and Dragons concept art, intricate details, "
            "pointy ears, wrinkled green skin, glowing yellow eyes, "
            "dramatic lighting"
        ),
        negative_prompt=(
            "3D, CGI, cartoon, anime, 2D vector, flat colors, blurry, "
            "photorealistic, photography, cute, clean skin, symmetrical "
            "angelic features, modern clothing"
        ),
        preset=_p("geometry_shift", lambda_dir=1.8, lambda_id=1e-5),
        comment="Гоблины, одиночный CLIP: выразительный стиль, но адверсариальные артефакты",
    ),
    "goblin_3clip": ExperimentConfig(
        target_prompt=(
            "a highly detailed dark fantasy portrait of a sinister goblin "
            "head, Dungeons and Dragons concept art, intricate details, "
            "pointy ears, wrinkled green skin, glowing yellow eyes, "
            "dramatic lighting"
        ),
        negative_prompt=(
            "3D, CGI, cartoon, anime, 2D vector, flat colors, blurry, "
            "photorealistic, photography, cute, clean skin, symmetrical "
            "angelic features, modern clothing"
        ),
        preset=_p(
            "geometry_shift",
            lambda_dir=1.8,
            lambda_id=1e-5,
            clip_models=CLIP_ENSEMBLE,
            crop_scale_min=0.65,
        ),
        comment="Гоблины, ансамбль из 3 CLIP: меньше артефактов, но «прилизанный» стиль",
    ),
    "winx_texture": ExperimentConfig(
        target_prompt=(
            "a highly detailed photorealistic portrait of a beautiful Winx "
            "Club fairy, gorgeous feminine face, flawless youthful skin, "
            "delicate pointy ears, vibrant glowing hair, sparkling magical "
            "eyes, iridescent ethereal makeup, macro photography, cinematic "
            "lighting, 8k resolution, hyperrealistic, Vogue magazine cover"
        ),
        negative_prompt=(
            "cartoon, anime, 2D vector, flat colors, drawing, painting, "
            "illustration, 3D, CGI, blurry, wrinkled skin, ugly, deformed, "
            "dull colors, dark fantasy, sinister, morbid"
        ),
        preset=_p("surface_texture"),
        comment="Фотореалистичные феи: текстурный режим, форма лица заморожена",
    ),
    "winx_texture_prompt_geometry_mode": ExperimentConfig(
        target_prompt=(
            "a highly detailed photorealistic portrait of a beautiful Winx "
            "Club fairy, gorgeous feminine face, flawless youthful skin, "
            "delicate pointy ears, vibrant glowing hair, sparkling magical "
            "eyes, iridescent ethereal makeup, macro photography, cinematic "
            "lighting, 8k resolution, hyperrealistic, Vogue magazine cover"
        ),
        negative_prompt=(
            "cartoon, anime, 2D vector, flat colors, drawing, painting, "
            "illustration, 3D, CGI, blurry, wrinkled skin, ugly, deformed, "
            "dull colors, dark fantasy, sinister, morbid"
        ),
        preset=_p("geometry_shift", lambda_id=1e-5),
        comment="Абляция: текстурная задача в геометрическом режиме — деградация качества",
    ),
    "winx_2d_geometry": ExperimentConfig(
        target_prompt=(
            "a face in the Winx Club 2D animated series art style, "
            "clean cel shading, bold dark outlines, flat saturated colors, "
            "large glossy almond-shaped eyes with bold lashes, small pointed "
            "nose, smooth flawless skin, soft rounded jaw, glossy lips, "
            "sleek anime-influenced proportions"
        ),
        negative_prompt=(
            "photorealistic, 3D, CGI, realistic human face, photography, "
            "realistic skin texture, detailed pores, volumetric lighting, "
            "hyperrealistic, glasses, tiny figures inside eyes, miniature "
            "characters, fairies in the eyes, small wings, emblem in eyes, "
            "detailed eye reflections, busy cluttered eyes"
        ),
        preset=_p("geometry_shift", lambda_id=1e-5),
        comment="2D-феи: полный слом геометрии, обезличивание в сторону Блум",
    ),
    "winx_2d_high_identity": ExperimentConfig(
        target_prompt=(
            "a face in a 2000s magical-girl 2D animated series art style, "
            "clean cel shading, bold dark outlines, flat saturated colors, "
            "large glossy almond-shaped eyes with bold lashes, small pointed "
            "nose, smooth flawless skin, soft rounded jaw, glossy lips, "
            "sleek anime-influenced proportions"
        ),
        negative_prompt=(
            "photorealistic, 3D, CGI, realistic human face, photography, "
            "realistic skin texture, detailed pores, volumetric lighting, "
            "hyperrealistic, glasses, tiny figures inside eyes, miniature "
            "characters, fairies in the eyes, small wings, emblem in eyes, "
            "detailed eye reflections, busy cluttered eyes"
        ),
        preset=_p("geometry_shift", lambda_id=0.03),
        comment="Фикс обезличивания: λ_id 1e-5 → 0.03, франшиза убрана из промпта",
    ),
    "anime_3clip": ExperimentConfig(
        target_prompt=(
            "a portrait in a modern anime art style, clean line art, "
            "cel shading, large expressive eyes, soft pastel colors, "
            "detailed glossy hair, smooth skin, high quality key visual"
        ),
        negative_prompt=(
            "photorealistic, 3D, CGI, photography, realistic skin texture, "
            "detailed pores, blurry, noisy texture, deformed face"
        ),
        preset=_p(
            "light_style",
            clip_models=CLIP_ENSEMBLE,
            crop_scale_min=0.65,
            iterations=700,
        ),
        comment="Аниме с ансамблем CLIP: проверка вклада ансамбля на лёгком стиле",
    ),
    "anime_best": ExperimentConfig(
        target_prompt=(
            "a portrait in a modern anime key visual art style, clean crisp "
            "line art, flat cel shading, large expressive glossy eyes with "
            "detailed highlights, small delicate nose and mouth, soft smooth "
            "skin without texture, detailed shiny flowing hair, vibrant soft "
            "pastel color palette, cartoonish background matching original composition, high quality official anime illustration"
        ),
        negative_prompt=(
            "photorealistic, 3D, CGI, photography, realistic skin, visible "
            "pores, noisy texture, colorful speckle noise, rainbow static, "
            "magenta and green artifacts, chromatic aberration, glitch, jpeg "
            "artifacts, deformed lips, deformed mouth, deformed face, extra eyes, "
            "western cartoon, blurry, lowres"
        ),
        preset=TrainingPreset(
            unfreeze_coarse=False,
            lr_lora=1.5e-3,
            coarse_rank=128,   
            middle_rank=256,   
            fine_rank=256,     
            rgb_rank=128,      
            lambda_dir=1.6,    
            lambda_glob=0.02,  
            lambda_id=0.15,    
            lambda_neg=0.5,    
            lambda_tv=8e-5,    
            use_blur=False,    
            crop_scale_min=0.75,  
            clip_models=("ViT-B/16", "ViT-B/32"),  
            num_augs=6,        
            iterations=350,
            use_scheduler=False,
        ),
        comment="Аниме (итерация 1): удержание фона через lambda_id, 350 шагов",
    ),
    "anime_experiment": ExperimentConfig(
        target_prompt=(
            "a portrait in a modern anime key visual art style, soft clean "
            "cel shading, large expressive glossy eyes with detailed "
            "highlights, small delicate nose and mouth, soft smooth skin "
            "without texture, smooth glossy anime hair with clean flat color "
            "blocks, vibrant soft pastel color palette, plain simple softly "
            "blurred out-of-focus background, high quality official anime "
            "illustration"
        ),
        negative_prompt=(
            "photorealistic, 3D, CGI, photography, realistic skin, visible "
            "pores, noisy texture, colorful speckle noise, rainbow static, "
            "magenta and green artifacts, chromatic aberration, glitch, jpeg "
            "artifacts, tangled black lines, dark wavy streaks, worm-like "
            "strands, black net pattern, mesh pattern, cross-hatching, "
            "scribbled outlines, busy cluttered background, intricate "
            "background detail, messy stringy hair strands over the "
            "background, deformed lips, deformed mouth, deformed face, extra "
            "eyes, caricature, exaggerated bushy eyebrows, rosy cheek blush "
            "circles, western cartoon, blurry, lowres"
        ),
        preset=TrainingPreset(
            unfreeze_coarse=False,
            lr_lora=1e-3,      # Ниже (было 1.5e-3): меньше overshoot middle/rgb → чище фон
            coarse_rank=32,    # Лёгкая геометрия (крупные пропорции головы)
            middle_rank=64,    # Срезали со 128: 64px — последний обучаемый слой, именно он
                               #   лепил структуру фоновой «паутины»; лицу этого ранга хватает
            fine_rank=0,       # Заморожены convs.8-15 — источник noise-жгутов (проверено)
            rgb_rank=48,       # Чуть ниже: меньше усиления контурного контраста в фоне
            lambda_dir=1.4,
            lambda_glob=0.02,
            lambda_id=0.2,
            lambda_neg=0.4,
            lambda_tv=1e-4,
            use_blur=True,
            crop_scale_min=0.65,
            clip_models=CLIP_ENSEMBLE,
            num_augs=6,
            iterations=300,
            use_scheduler=True,
            focus_foreground=True,  # CLIP видит только лицо+волосы, фон замаскирован серым
            lambda_bg=6.0,          # Выше (было 3.0): дожать «паутину» в углах
            bg_target="flatten",    # Фон → плоский средний цвет (на-домене для аниме key visual)
            mask_radius_x=0.52,     # Шире: боковые пряди волос — полноценный передний план
            mask_radius_y=0.66,     # Выше: захватить макушку/чёлку
            mask_softness=0.06,     # Резче край: сузить «серую зону» на границе, где течёт взлом
        ),
        comment="Аниме (эксперимент): фокус на переднем плане — маска CLIP + flatten фона, дожата граница/углы",
    ),
    "minecraft": ExperimentConfig(
        target_prompt=(
            "a Minecraft character head, blocky cubic voxel geometry, "
            "low resolution pixelated texture, flat square face, "
            "8-bit game art style"
        ),
        negative_prompt=(
            "photorealistic, photography, smooth curves, round shapes, "
            "detailed skin, high resolution texture, blurry, noise"
        ),
        preset=_p(
            "geometry_shift",
            lambda_dir=2.0,
            lambda_id=1e-5,
            lambda_neg=1.0,
            iterations=700,
        ),
        comment="Неудачный домен: воксельная геометрия за пределами CLIP-гайданса",
    ),
}
