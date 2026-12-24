# Docker

A slim image for the HTTP transport. It does **not** include PostgreSQL, pgvector,
or an embedding/chat server — those are external services you operate yourself.

## Images

| Registry | Path |
|---|---|
| GHCR | `ghcr.io/evrelse12/memory-mcp-server` |
| Docker Hub | `docker.io/evrelse/memory-mcp-server` |

Tags: `0.11.0`, `0.11`, `latest`. Platforms: `linux/amd64`, `linux/arm64`.

```bash
docker pull ghcr.io/evrelse12/memory-mcp-server:0.11.0
```

> GHCR packages are private until you set the package visibility to Public once;
> otherwise anonymous `docker pull` fails.

## What "slim" means

The image installs the core only — no `[onnx]` extra. Consequences:

- **Embeddings must come from an external server.** Set `MEMORY_EMBEDDING_API_URL`
  to a reachable endpoint; without it, nodes stay unembedded and the dense channel
  is empty.
- **NLI is unavailable**, so Reflection runs critic-only. The `/models` volume is
  provisioned for a future image variant that ships the ONNX stack; in this image
  nothing downloads into it.

## Quick start

```bash
docker run --rm \
  -e MEMORY_TRANSPORT=http \
  -e MEMORY_HTTP_HOST=0.0.0.0 \
  -e MEMORY_HTTP_TOKEN=$(openssl rand -base64 32) \
  -e MEMORY_EMBEDDING_API_URL=http://host.docker.internal:8081 \
  -e MEMORY_LLM_API_URL=http://host.docker.internal:9931 \
  --add-host host.docker.internal:host-gateway \
  -v memory-data:/data:rw \
  -v memory-models:/models:rw \
  -p 127.0.0.1:8090:8090 \
  ghcr.io/evrelse12/memory-mcp-server:0.11.0
```

`host.docker.internal` is how the container reaches servers running on the host:
inside a container, `127.0.0.1` is the container itself.

## Volumes

| Path | Purpose | Owner |
|---|---|---|
| `/data` | SQLite database (`/data/db/memory.db`), logs | uid 10001 |
| `/models` | reserved for model caches (unused in the slim image) | uid 10001 |

Named volumes inherit ownership from the image. An existing bind mount must be
chown'd by hand:

```bash
sudo chown -R 10001:10001 /host/path/data
```

## compose

`docker-compose.yml` runs the same image with named volumes and the host gateway.
It reads `.env` — start from `.env.example`.

```bash
cp .env.example .env
MEMORY_HTTP_TOKEN=$(openssl rand -base64 32) docker compose up -d
docker compose logs -f memory
```

Test a local build before publication:

```bash
MEMORY_IMAGE=memory-mcp:local MEMORY_HTTP_TOKEN=smoketoken docker compose up -d
```

Postgres is **not** part of the compose file. To use it, set `MEMORY_BACKEND=postgres`
and `MEMORY_PG_DSN` in `.env`, pointing at your own server; the app creates the
`vector` extension itself, but the pgvector package must be installed there.

## stdio mode

The same image speaks stdio when `MEMORY_TRANSPORT=stdio` (the default). The
healthcheck short-circuits in that mode, since there is no port to probe.

```bash
docker run --rm -i -e MEMORY_TRANSPORT=stdio \
  -v memory-data:/data:rw ghcr.io/evrelse12/memory-mcp-server:0.11.0
```

## Security

- **No token → loopback only.** The default `MEMORY_HTTP_HOST` is `127.0.0.1`, and
  the server logs that it is unreachable from outside. Inside a container that
  means unreachable from the host — set both host and token deliberately.
- **Non-loopback without a token is allowed but loud.** The server logs
  `INSECURE: HTTP bound to … WITHOUT a bearer token`. Anyone who can reach the port
  can read and rewrite your memory. Generate a token:
  `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
- **Publish to host loopback.** `-p 127.0.0.1:8090:8090` keeps the port off the
  network; widen it only when you mean to.
- **Non-root.** The process runs as uid 10001.

## Updating

Pull the new tag and restart; migrations apply on first start. If the embedding
model or dimension changed, startup fails fast on purpose — migrate deliberately
rather than editing the env var to silence it.
