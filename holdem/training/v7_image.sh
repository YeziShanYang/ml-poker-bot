#!/bin/bash
# Assemble a Chipzen image build folder for a v7 heads-up model (bot/v7_bot.py). It does not build or
# upload anything.
#
#   bash holdem/training/v7_image.sh <v7 checkpoint .npz> <out folder> [<v6 models folder for multiway hands>]
#
# The folder holds the bot code (v7_bot.py as the entry point, bot.py and nlhe/ for the multiway
# fallback), models/v7.npz, models/preflop_pairs.npz (v7's preflop equity table), models/tables.npz and,
# when given, the v6 models under models/multiway/ (a v7 heads-up image otherwise checks or folds when
# three or more players are dealt in). The Dockerfile compiles the strategy modules with Cython as the
# v6 image does. Then, from the folder (as for v6.1, colima with Rosetta):
#   docker buildx build --platform linux/amd64 --provenance=false --sbom=false --load -t holdem-v7:hu .
#   docker save holdem-v7:hu | gzip > holdem-v7-hu.tar.gz
set -euo pipefail
MODEL=${1:?v7 checkpoint .npz}
OUT=${2:?output folder}
MULTI=${3:-}
HOLDEM=$(cd "$(dirname "$0")/.." && pwd)
PAIRS=${PAIRS:-$HOLDEM/training/runs/v7_tables/preflop_pairs.npz}
[ -f "$MODEL" ] || { echo "missing $MODEL"; exit 1; }
[ -f "$PAIRS" ] || { echo "missing $PAIRS (training/build_v7_tables.py)"; exit 1; }
[ ! -e "$OUT" ] || { echo "$OUT exists; choose a new folder"; exit 1; }
mkdir -p "$OUT/models" "$OUT/nlhe"
cp "$HOLDEM/bot/v7_bot.py" "$HOLDEM/bot/bot.py" "$OUT/"
cp "$HOLDEM"/bot/nlhe/*.py "$OUT/nlhe/"
cp "$MODEL" "$OUT/models/v7.npz"
cp "$PAIRS" "$OUT/models/preflop_pairs.npz"
cp "$HOLDEM/bot/models/tables.npz" "$OUT/models/"
if [ -n "$MULTI" ]; then
    mkdir -p "$OUT/models/multiway"
    cp -R "$MULTI"/. "$OUT/models/multiway/"
fi
printf 'chipzen-bot==0.7.1\nnumpy==2.5.5\n' > "$OUT/requirements.txt"
cat > "$OUT/Dockerfile" <<'EOF'
# syntax=docker/dockerfile:1.7
# Chipzen image for the v7 heads-up bot: strategy modules compiled to Cython extensions in a builder
# stage; only the compiled modules, the weights and the runtime dependencies reach the final image.
FROM python:3.12-slim@sha256:dd29372629eeba2dd003fd9e9d35a5b8236c44727875a0364254b5127af88e65 AS builder
WORKDIR /build
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "cython==3.0.*" "setuptools>=68"
COPY v7_bot.py bot.py ./
COPY nlhe/ ./nlhe/
RUN cythonize -i -3 v7_bot.py bot.py $(ls nlhe/*.py | grep -v __init__) \
    && rm -f v7_bot.py v7_bot.c bot.py bot.c $(ls nlhe/*.py | grep -v __init__) nlhe/*.c \
    && rm -rf build

FROM python:3.12-slim@sha256:dd29372629eeba2dd003fd9e9d35a5b8236c44727875a0364254b5127af88e65
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /bot
COPY requirements.txt .
RUN pip install -r requirements.txt \
    && find /usr/local/lib/python3.12 -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true \
    && find /usr/local/lib/python3.12 -type d -name tests -exec rm -rf {} + 2>/dev/null || true
COPY --from=builder /build/*.so /bot/
COPY --from=builder /build/nlhe/ /bot/nlhe/
COPY models/ /bot/models/
RUN groupadd --system --gid 10001 bot && \
    useradd --system --uid 10001 --gid bot --home-dir /bot --shell /usr/sbin/nologin bot && \
    chown -R bot:bot /bot && \
    find / -xdev -perm /6000 -type f -exec chmod a-s {} +
USER 10001
ENTRYPOINT ["python", "-c", "from v7_bot import main; main()"]
EOF
echo "build folder $OUT: $(du -sh "$OUT" | cut -f1); model sha256 $(shasum -a 256 "$MODEL" | cut -c1-16)"
