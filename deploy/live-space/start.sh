#!/bin/sh
# Boot of the hosted live view. Everything slow happens once, into the Space's
# persistent storage (/data): the checkpoint download (~56 GB) and the viewer
# render. Later boots only load the weights onto the GPU and calibrate.
set -eu

MODEL_REPO="${LIVE_MODEL:-Qwen/Qwen4-35B-A3B-FP8}"
MODEL_DIR="/data/model/$(echo "$MODEL_REPO" | tr / _)"
# LIVE_3D=1 serves the 3D viewer instead of the 2D one (their bins differ,
# so one session lights one of them).
if [ "${LIVE_3D:-0}" = 1 ]; then VIEW=3d; THREE_D=--3d; else VIEW=2d; THREE_D=; fi
VIEWER="/data/viewer/$(echo "$MODEL_REPO" | tr / _)-$VIEW"

vulkaninfo --summary 2>&1 | sed -n '/Devices:/,$p' | head -20 || true

if [ ! -f "$MODEL_DIR/.complete" ]; then
    echo "[space] downloading $MODEL_REPO into $MODEL_DIR (first boot only)"
    hf download "$MODEL_REPO" --local-dir "$MODEL_DIR"
    touch "$MODEL_DIR/.complete"
fi

if [ ! -f "$VIEWER/index.html" ]; then
    echo "[space] rendering the $VIEW viewer into $VIEWER (first boot only)"
    rm -rf "$VIEWER.tmp"
    modelweightvis "$MODEL_DIR" --out "$VIEWER.tmp" --title "$MODEL_REPO" $THREE_D --live-text-only
    mv "$VIEWER.tmp" "$VIEWER"
fi

exec modelweightvis --live "$MODEL_DIR" --live-viewer "$VIEWER" $THREE_D \
    --live-public --live-port 7860 --live-no-open \
    --live-max-tokens "${LIVE_MAX_TOKENS:-300}"
