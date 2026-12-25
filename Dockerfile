FROM ghcr.io/astral-sh/uv:0.13.17 AS uv

FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    PATH="/app/.venv/bin:$PATH" \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        git \
        openjdk-17-jre-headless \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /uvx /bin/

WORKDIR /app

COPY pyproject.toml setup.py README.md MANIFEST.in uv.lock ./
COPY src/ ./src/
COPY configs/ ./configs/
COPY skills/ ./skills/

ARG UV_EXTRAS=""
RUN uv sync --frozen --no-dev --python /usr/local/bin/python3.12 ${UV_EXTRAS} \
    && rm -rf /tmp/.cache/uv /root/.cache/uv

RUN groupadd --gid 10001 dataops \
    && useradd --uid 10001 --gid 10001 --home-dir /tmp --no-create-home --shell /usr/sbin/nologin dataops \
    && mkdir -p /data/runs /data/workspace \
    && chown -R 10001:10001 /data /app

USER 10001:10001

EXPOSE 8787
STOPSIGNAL SIGTERM

HEALTHCHECK --interval=5s --timeout=3s --start-period=5s --retries=6 \
    CMD ["python", "-c", "import urllib.request; response = urllib.request.urlopen('http://127.0.0.1:8787/healthz', timeout=2); raise SystemExit(0 if response.status == 200 else 1)"]

ENTRYPOINT ["/app/.venv/bin/dataops-harness"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8787", "--workspace", "/data/workspace", "--runs-dir", "/data/runs", "--policies-config", "/app/configs/policies.yaml"]
