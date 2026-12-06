# A hosted live view of Qwen4-35B-A3B (FP8) on an 80 GB NVIDIA GPU Space:
# the live-engine WebGPU kernels run natively on Vulkan through wgpu.
# See README.md in this folder, and `--live-public` in the main README.

FROM rust:1.95-bookworm AS build
ARG MODELWEIGHTVIS_REPO=https://github.com/znation/modelweightvis.git
ARG MODELWEIGHTVIS_REV=main
RUN apt-get update && apt-get install -y --no-install-recommends cmake pkg-config libssl-dev \
    && rm -rf /var/lib/apt/lists/*
RUN git clone "$MODELWEIGHTVIS_REPO" /src && git -C /src checkout "$MODELWEIGHTVIS_REV"
WORKDIR /src
RUN cargo build --release --bin modelweightvis

FROM ubuntu:24.04
# The Vulkan loader; the NVIDIA driver's Vulkan library is mounted into the
# container by the NVIDIA runtime when the graphics capability is asked for.
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
RUN apt-get update && apt-get install -y --no-install-recommends \
        libvulkan1 vulkan-tools ca-certificates python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/hf && /opt/hf/bin/pip install --no-cache-dir "huggingface_hub[cli,hf_xet]"
COPY nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json
COPY --from=build /src/target/release/modelweightvis /usr/local/bin/modelweightvis
COPY start.sh /usr/local/bin/start.sh

# Spaces run as uid 1000.
RUN useradd -m -u 1000 user
USER user
ENV PATH=/opt/hf/bin:$PATH HF_HOME=/data/hf
EXPOSE 7860
CMD ["/usr/local/bin/start.sh"]
