# syntax=docker/dockerfile:1

########## builder ##########
FROM python:3.12-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

# Compilers live only in the builder: wheels exist for amd64/arm64, but a source
# fallback must not break the build. They never reach the runtime image.
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /src
COPY pyproject.toml README.md ./
COPY memory_mcp ./memory_mcp
# Slim by design: no [onnx] extra. Embeddings come from an external server.
RUN pip install .

########## runtime ##########
FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.title="memory-mcp-server" \
      org.opencontainers.image.description="Persistent, verified long-term memory for local LLMs (MCP)" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.source="https://github.com/evrelse12/memory-mcp-server"

# MEMORY_HTTP_HOST is deliberately NOT set: the app defaults to loopback.
# Exposing the port is an explicit operator choice (see docs/DOCKER.md).
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    MEMORY_DATA_DIR=/data \
    MEMORY_NLI_MODEL_DIR=/models/nli \
    MEMORY_LOG_TO_FILE=false \
    HF_HOME=/models/hf \
    FASTMCP_CHECK_FOR_UPDATES=off \
    FASTMCP_TELEMETRY_MODE=off \
    FASTMCP_SHOW_SERVER_BANNER=false

RUN groupadd -g 10001 app \
 && useradd -u 10001 -g app -d /home/app -m -s /usr/sbin/nologin app \
 && mkdir -p /data /models \
 && chown -R app:app /data /models /home/app

COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY --chown=app:app main.py ./

USER app
VOLUME ["/data", "/models"]
EXPOSE 8090

# stdio mode has no port: the check short-circuits instead of failing.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os,socket; h=os.getenv('MEMORY_HTTP_HOST','127.0.0.1'); p=int(os.getenv('MEMORY_HTTP_PORT','8090')); os.getenv('MEMORY_TRANSPORT','stdio')=='http' and socket.create_connection((h,p),3).close()"

ENTRYPOINT ["memory-mcp"]
