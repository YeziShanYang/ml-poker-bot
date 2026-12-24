# syntax=docker/dockerfile:1.7
# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
#
# Build:   docker build --platform linux/amd64 -t fog-bot .
# Export:  docker save fog-bot | gzip > fog-bot.tar.gz

# Stage 1: compile the engine and bot.py. No source reaches the final image.
FROM python:3.12-slim@sha256:dd29372629eeba2dd003fd9e9d35a5b8236c44727875a0364254b5127af88e65 AS builder
WORKDIR /build
RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ libc6-dev \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "cython==3.0.*" "setuptools>=68"
COPY bot.py ./
COPY engine/ ./engine/
# Two builds: any x86-64, and one for CPUs with AVX2 and BMI2. bot.py picks one at start-up.
RUN mkdir out \
    && g++ -O3 -std=c++17 -static -s engine/main.cpp -o out/engine \
    && g++ -O3 -std=c++17 -static -s -march=x86-64-v3 engine/main.cpp -o out/engine-v3 \
    && echo ready | ./out/engine | grep -q readyok
RUN cythonize -i bot.py && rm bot.py

# Stage 2: the SDK, the compiled module and the engine.
FROM python:3.12-slim@sha256:dd29372629eeba2dd003fd9e9d35a5b8236c44727875a0364254b5127af88e65
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /bot
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY --chmod=0555 --from=builder /build/out/ /bot/engine/
COPY --from=builder /build/*.so /bot/
# Non-root, with the base image's setuid files cleared. Keep this step last.
RUN groupadd --system --gid 10001 bot && \
    useradd --system --uid 10001 --gid bot --home-dir /bot --shell /usr/sbin/nologin bot && \
    chown bot:bot /bot /bot/*.so && \
    find / -xdev -perm /6000 -type f -exec chmod a-s {} +
USER 10001
ENTRYPOINT ["python", "-c", "from bot import main; main()"]
