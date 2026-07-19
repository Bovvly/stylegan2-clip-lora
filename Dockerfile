# CUDA devel-образ обязателен: расширения StyleGAN2 (fused_act, upfirdn2d)
# компилируются ninja/nvcc при первом запуске на GPU.
FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-dev python3.11-venv \
    curl git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

WORKDIR /app
COPY pyproject.toml uv.lock* ./
COPY src ./src
COPY scripts ./scripts
COPY README.md ./

RUN uv sync --python 3.11

# Базовый чекпоинт StyleGAN2-FFHQ монтируется томом либо скачивается здесь:
# RUN curl -L -o stylegan2-ffhq-config-f.pt \
#     https://huggingface.co/akhaliq/OneshotCLIP-stylegan2-ffhq/resolve/main/stylegan2-ffhq-config-f.pt

ENTRYPOINT ["uv", "run"]
CMD ["python", "scripts/train.py", "--list"]
