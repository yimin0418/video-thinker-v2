# Unified base image for all Video-Thinker v2 Harbor tasks (build once, reuse everywhere).
# IMPORTANT: Never COPY large .mp4 files into per-task images; mount /mnt/videos_ro read-only!
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VT2_RUNTIME_HOME=/opt/vt2_runtime \
    VT2_VIDEOS_RO=/mnt/videos_ro

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    numpy \
    scipy \
    opencv-python-headless \
    scenedetect \
    pillow

WORKDIR /opt/vt2_runtime
COPY export/zoom_clip.py /opt/vt2_runtime/tools/zoom_clip.py
ENV PYTHONPATH="/opt/vt2_runtime:${PYTHONPATH}"
RUN chmod +x /opt/vt2_runtime/tools/zoom_clip.py \
    && ln -sf /opt/vt2_runtime/tools/zoom_clip.py /usr/local/bin/zoom_clip

RUN mkdir -p /workspace /workspace/overview /workspace/clips /logs/verifier /mnt/videos_ro
WORKDIR /workspace

CMD ["/bin/bash"]
