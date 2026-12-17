# From the project directory:
#   docker build --platform linux/amd64 -f tests/ubuntu/Dockerfile -t beamline-workbench-check .
#   docker run --rm --platform linux/amd64 --network=none \
#     --mount "type=bind,source=/absolute/path/to/Ray-UI-r1.160.56-Ubuntu24.04-x86_64-installer,target=/input/rayui-installer,readonly" \
#     beamline-workbench-check
FROM ubuntu:24.04

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates python3-venv python3-tk xvfb xauth fonts-dejavu-core \
    libegl1 libgl1 libgl1-mesa-dri libglu1-mesa libdbus-1-3 libfontconfig1 libfreetype6 \
    libglib2.0-0t64 libgomp1 libwayland-client0 libwayland-cursor0 libwayland-egl1 \
    libx11-6 libx11-xcb1 libxcb1 libxcb-randr0 libxcb-render0 libxcb-shape0 libxcb-shm0 \
    libxcb-sync1 libxcb-xfixes0 libxcb-xkb1 libxkbcommon0 libxkbcommon-x11-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workbench
COPY pyproject.toml README.md beamline_workbench.py ./
COPY tools/validation/ tools/validation/
COPY src/ src/
COPY files/ files/
COPY tests/ tests/
RUN python3 -m venv /opt/beamline && /opt/beamline/bin/python -m pip install --no-cache-dir '.[cooling]' \
    && useradd --create-home --uid 10001 workbench

ENV PATH="/opt/beamline/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
USER workbench
ENTRYPOINT ["/bin/bash", "/workbench/tests/ubuntu/check.sh"]
