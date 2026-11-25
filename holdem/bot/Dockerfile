# syntax=docker/dockerfile:1.7
#
# Chipzen image for the transformer hold'em bot, following the SDK's IP-protected
# Python starter: the strategy modules are compiled to Cython extensions in a
# builder stage, and only the compiled .so files, the model weights and the
# runtime dependencies reach the final image.
#
# Build (from this directory):  docker build -t holdem-transformer:v1 .
# Check non-root:               docker run --rm --entrypoint id holdem-transformer:v1
# Export for upload:            docker save holdem-transformer:v1 | gzip > holdem-transformer.tar.gz

FROM python:3.12-slim@sha256:dd29372629eeba2dd003fd9e9d35a5b8236c44727875a0364254b5127af88e65 AS builder
WORKDIR /build
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "cython==3.0.*" "setuptools>=68"
COPY bot.py ./
COPY nlhe/ ./nlhe/
# Compile every strategy module; nlhe/__init__.py (a docstring) stays as source.
RUN cythonize -i -3 bot.py $(ls nlhe/*.py | grep -v __init__) \
    && rm -f bot.py bot.c $(ls nlhe/*.py | grep -v __init__) nlhe/*.c \
    && rm -rf build

FROM python:3.12-slim@sha256:dd29372629eeba2dd003fd9e9d35a5b8236c44727875a0364254b5127af88e65
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1
WORKDIR /bot
COPY requirements.txt .
RUN pip install -r requirements.txt \
    && find /usr/local/lib/python3.12 -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true \
    && find /usr/local/lib/python3.12 -type d -name tests -exec rm -rf {} + 2>/dev/null || true
COPY --from=builder /build/*.so /bot/
COPY --from=builder /build/nlhe/ /bot/nlhe/
COPY models/policy.npz models/query.npz models/range.npz models/tables.npz models/tournament.npz \
     models/tournament_table.npz /bot/models/
RUN groupadd --system --gid 10001 bot && \
    useradd --system --uid 10001 --gid bot --home-dir /bot --shell /usr/sbin/nologin bot && \
    chown -R bot:bot /bot && \
    find / -xdev -perm /6000 -type f -exec chmod a-s {} +
USER 10001
ENTRYPOINT ["python", "-c", "from bot import main; main()"]
