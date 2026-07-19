# StyleGAN2 + CLIP: доменная адаптация генератора лиц

Реимплементация идеи **CLIP-Guided Domain Adaptation of Image Generators** (в духе StyleGAN-NADA): предобученный StyleGAN2-FFHQ переводится в новый визуальный домен (аниме, гоблины, 2D-мультипликация и т.д.) **без единой картинки целевого домена** — только по текстовому описанию через CLIP-гайданс.

Ключевые особенности реализации:

- **LoRA-адаптеры вместо полного дообучения**: слои синтез-сети делятся на группы по разрешению (coarse / middle / fine / to_rgb), каждой группе назначается свой ранг. Веса адаптера для домена занимают мегабайты вместо гигабайта полной копии генератора.
- **Три пресета под уровень задачи**: `geometry_shift` (слом геометрии), `surface_texture` (текстуры и материалы при замороженной форме), `light_style` (лёгкая стилизация).
- **Направленный CLIP-лосс** + глобальный, identity-, негативный и TV-лоссы; поддержка **ансамбля из нескольких CLIP-моделей** для борьбы с адверсариальными артефактами.
- Полное описание метода и экспериментов — в отчёте **[REPORT.md](REPORT.md)**.

## Примеры результатов

| Домен | Результат |
|---|---|
| Гоблины (dark fantasy, ансамбль из 3 CLIP) | ![goblins](assets/goblins_3clip_0700.jpg) |
| Феи в фотореалистичном стиле (текстурный режим) | ![winx texture](assets/winx_texture_mode_0700.jpg) |
| 2D-мультипликация, феи (слом геометрии, повышенный identity) | ![winx 2d](assets/winx_geometry_high_identity.jpg) |
| Аниме (ансамбль из 3 CLIP) | ![anime](assets/anime_3clip_0700.jpg) |

Больше сравнений (в т.ч. неудачные режимы и абляции) — в [REPORT.md](REPORT.md).

## Структура репозитория

```
├── src/stylegan_clip/        # основной пакет
│   ├── stylegan2/            # вендоренный StyleGAN2 (rosinality) + CUDA-ядра
│   ├── presets.py            # пресеты обучения и конфигурации экспериментов
│   ├── lora.py               # LoRA-параметризация, инъекция, save/load адаптера
│   ├── losses.py             # направленный CLIP-лосс (одиночный / ансамбль)
│   ├── generator.py          # загрузка StyleGAN2-FFHQ
│   ├── training.py           # цикл обучения train_domain
│   └── inference.py          # сетки сравнения «оригинал vs домен»
├── webapp/                   # веб-сервис StyleCLIP Studio (FastAPI + SPA)
│   ├── app.py                # маршруты API и раздача статики
│   ├── engine.py             # ленивый инференс: генерация, сравнение, проекция
│   ├── jobs.py               # менеджер задач обучения (реальный + демо-режим)
│   ├── registry.py           # реестр моделей галереи
│   └── static/               # фронтенд без сборки (HTML/CSS/JS)
├── scripts/
│   ├── train.py              # CLI обучения
│   ├── inference.py          # CLI инференса
│   └── smoke_web.py          # смоук-тест веб-сервиса (CI)
├── notebooks/
│   ├── validation.ipynb      # инференс в Colab (валидационный ноутбук)
│   ├── training.ipynb        # обучение в Colab
│   └── research_archive.ipynb# исходный исследовательский ноутбук (архив)
├── tests/                    # тесты LoRA-ядра (pytest, GPU не нужен)
├── docs/research_notes.md    # рабочие заметки исследования
├── assets/                   # сжатые картинки для README/отчёта
├── sources/                  # оригинальные полноразмерные результаты
├── REPORT.md                 # отчёт: метод, эксперименты, выводы
└── Dockerfile
```

## Установка

Требования: Python ≥ 3.10, NVIDIA GPU (CUDA-ядра StyleGAN2 компилируются при первом запуске; обучение на CPU нецелесообразно).

### Вариант 1: uv (рекомендуется)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # если uv ещё не установлен
git clone https://github.com/YOUR_GITHUB_USERNAME/stylegan-clip.git
cd stylegan-clip
uv sync
```

`uv sync` создаст виртуальное окружение `.venv` и установит зависимости из `pyproject.toml` вместе с самим пакетом `stylegan_clip`.

### Вариант 2: Docker

```bash
docker build -t stylegan-clip .
docker run --gpus all -v $(pwd)/weights:/app/weights stylegan-clip \
    python scripts/train.py --experiment goblin_3clip --ckpt weights/stylegan2-ffhq-config-f.pt
```

### Вариант 3: Google Colab

Ничего не устанавливайте локально — откройте [notebooks/validation.ipynb](notebooks/validation.ipynb) (инференс) или [notebooks/training.ipynb](notebooks/training.ipynb) (обучение) в Colab с GPU-рантаймом; ячейки установки всё сделают сами.

## Веб-интерфейс (StyleCLIP Studio)

Графический сервис для тестирования и обучения доменов прямо в браузере —
минималистичный, с двумя вкладками:

1. **Галерея / Генерация.** Витрина доменов с превью, промптами и параметрами
   обучения. Для выбранной модели можно сгенерировать новое лицо (с контролем
   `seed` / `truncation` / числа лиц и режимом сравнения «оригинал vs домен»)
   или **загрузить своё фото** — оно проецируется в латент (GAN-инверсия) и
   переводится в целевой домен. Веса адаптера скачиваются одним кликом.
2. **Обучение.** Форма нового домена (целевой/негативный промпт, режим
   адаптации, расширенные гиперпараметры, ансамбль CLIP) запускает обучение с
   **живым прогрессом**: кривая лосса, периодические тестовые изображения и лог.
   Готовая модель сохраняется в галерею и доступна для скачивания.

### Запуск

```bash
uv sync --extra web            # веб-зависимости (fastapi, uvicorn, pillow, …)
uv run python -m webapp        # http://localhost:8000
```

Либо через Docker Compose (проброс GPU и монтирование чекпоинта — в
[docker-compose.yml](docker-compose.yml)):

```bash
docker compose up --build
```

### Демо-режим

Без GPU или базового чекпоинта сервис поднимается в **демо-режиме**: интерфейс
и весь пользовательский путь (включая цикл обучения с прогрессом и превью)
полностью работоспособны, а тяжёлый инференс/обучение симулируются. Для
реального инференса положите `stylegan2-ffhq-config-f.pt` в корень проекта
(или задайте путь через `STYLEGAN_CLIP_CKPT`) и перезапустите сервис.

Переменные окружения: `PORT` / `HOST` (адрес), `STYLEGAN_CLIP_CKPT` (базовый
чекпоинт), `STYLEGAN_CLIP_DATA` (директория галереи и превью),
`STYLEGAN_CLIP_DEMO=1` (принудительная симуляция).

### Развёртывание через GitHub

Репозиторий готов к запуску сразу после клонирования: смоук-тест веб-сервиса
гоняется в [CI](.github/workflows/ci.yml) без ML-зависимостей (демо-режим), а
для production есть [Dockerfile.web](Dockerfile.web) и `docker-compose.yml`.
На хосте с GPU достаточно `docker compose up` с примонтированным чекпоинтом.

## Веса моделей

| Модель | Ссылка |
|---|---|
| Базовый StyleGAN2-FFHQ (`stylegan2-ffhq-config-f.pt`, ~364 MB) | [HuggingFace](https://huggingface.co/akhaliq/OneshotCLIP-stylegan2-ffhq/resolve/main/stylegan2-ffhq-config-f.pt) |
| Обученные LoRA-адаптеры доменов | *добавьте ссылку на Google Drive / HuggingFace* |

```bash
wget https://huggingface.co/akhaliq/OneshotCLIP-stylegan2-ffhq/resolve/main/stylegan2-ffhq-config-f.pt
```

Чекпоинт адаптера самодостаточен: внутри лежат обучаемые веса **и** пресет, по которому `load_adapter` восстанавливает структуру LoRA — при загрузке ничего указывать вручную не нужно.

## Запуск

### Обучение

Воспроизведение эксперимента из отчёта (полный список: `--list`):

```bash
uv run python scripts/train.py --experiment goblin_3clip
```

Собственный домен на стандартном пресете:

```bash
uv run python scripts/train.py --preset surface_texture \
    --target-prompt "a portrait of a zombie, rotten green skin, horror movie still" \
    --negative-prompt "cartoon, anime, blurry, healthy skin" \
    --adapter-path checkpoints/zombie.pt --seed 42
```

Точечные переопределения полей пресета — через `--override`:

```bash
uv run python scripts/train.py --experiment winx_2d_geometry \
    --override lambda_id=0.03 --override iterations=500
```

Превью обучения сохраняются в `output_samples/`, итоговый адаптер — по пути `--adapter-path`.

### Инференс

```bash
uv run python scripts/inference.py --adapter checkpoints/zombie.pt \
    --batch 3 --seed 42 --out comparison.png
```

Скрипт строит сетку: слева — исходное лицо FFHQ, справа — то же лицо в целевом домене (латенты общие, сравнение честное).

### Валидация в Colab

[notebooks/validation.ipynb](notebooks/validation.ipynb) — загружает базовый чекпоинт и адаптер, строит сравнение прямо в ячейке. Перед запуском подставьте в ячейку загрузки ID файла адаптера с Google Drive.

## Благодарности

- Реализация StyleGAN2 — [rosinality/stylegan2-pytorch](https://github.com/rosinality/stylegan2-pytorch) (вендорена в `src/stylegan_clip/stylegan2/`, MIT + NVIDIA Source Code License-NC для CUDA-ядер).
- Идеи метода — [StyleGAN-NADA](https://arxiv.org/abs/2108.00946), [StyleCLIP](https://arxiv.org/abs/2103.17249).
- Базовые веса FFHQ — [akhaliq/OneshotCLIP-stylegan2-ffhq](https://huggingface.co/akhaliq/OneshotCLIP-stylegan2-ffhq).
