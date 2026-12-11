# syntax=docker/dockerfile:1
#
# Image of selene-mcp, the MCP server of the engine, built from the root of the repository:
#
#   services/mcp/image/build.sh
#
# The build installs, without any index and without building anything:
# - the runtime dependencies of services/mcp/requirements.lock, from the wheels that
#   build.sh downloaded into dist/mcp/wheelhouse, checked by the hashes of the lock;
# - the engine wheel and the selene-mcp wheel built from the same commit, checked against
#   ENGINE_WHEEL_SHA256 and SERVER_WHEEL_SHA256: a missing, ambiguous or different wheel
#   fails the build, and no other engine is ever fetched.
# The final stage also upgrades libc6 and libc-bin from the Debian security archive, the
# only access to a package index of the build.
# The image runs as the non-root user 10001 on a read-only root file system. It holds no
# secret and no data but the bundled synthetic example: the token and the datasets come
# from the environment and a mounted directory. Configuration: docs/mcp.md.

# Python 3.13, Debian slim, pinned by the digest of its manifest list (as the service).
ARG PYTHON_IMAGE=docker.io/library/python:3.13-slim@sha256:7249d5587b78209a006dc4a3b5340678f84ea729239193aa559962cd8c1fce50

FROM ${PYTHON_IMAGE} AS build

ARG ENGINE_VERSION
ARG ENGINE_WHEEL_SHA256
ARG SERVER_VERSION
ARG SERVER_WHEEL_SHA256
ARG COMMIT

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_INPUT=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY services/mcp/requirements.lock /build/requirements.lock
COPY dist/mcp/ /build/dist/

RUN set -eu; \
    for name in ENGINE_VERSION ENGINE_WHEEL_SHA256 SERVER_VERSION SERVER_WHEEL_SHA256 COMMIT; do \
      eval "value=\${$name:-}"; \
      [ -n "$value" ] || { echo "build argument $name is required" >&2; exit 1; }; \
    done; \
    cd /build/dist; \
    engine="civiqhub_selene-${ENGINE_VERSION}-py3-none-any.whl"; \
    server="selene_mcp-${SERVER_VERSION}-py3-none-any.whl"; \
    [ "$(ls -1 ./*.whl | wc -l)" -eq 2 ] || { echo "dist/mcp holds other wheels than the two of this commit" >&2; ls -1 >&2; exit 1; }; \
    [ -f "$engine" ] || { echo "the engine wheel $engine is missing" >&2; exit 1; }; \
    [ -f "$server" ] || { echo "the server wheel $server is missing" >&2; exit 1; }; \
    echo "$ENGINE_WHEEL_SHA256  $engine" | sha256sum -c -; \
    echo "$SERVER_WHEEL_SHA256  $server" | sha256sum -c -; \
    python -m venv --without-pip /opt/selene; \
    python -m pip --python /opt/selene/bin/python install --no-index --no-deps \
      --find-links /build/dist/wheelhouse --require-hashes -r /build/requirements.lock; \
    python -m pip --python /opt/selene/bin/python install --no-index --no-deps \
      "/build/dist/$engine" "/build/dist/$server"; \
    python -m pip --python /opt/selene/bin/python check; \
    /opt/selene/bin/python -c "import sys, civiqhub_selene, selene_mcp; \
assert civiqhub_selene.__version__ == sys.argv[1], (civiqhub_selene.__version__, sys.argv[1]); \
assert selene_mcp.__version__ == sys.argv[2], (selene_mcp.__version__, sys.argv[2])" \
      "$ENGINE_VERSION" "$SERVER_VERSION"; \
    /opt/selene/bin/python -m compileall -q /opt/selene/lib


FROM ${PYTHON_IMAGE}

# glibc: Debian security fix for CVE-2026-136270 (DSA-6693-1), not yet in the pinned base
# image. Remove this block when the digest above ships libc6 and libc-bin 2.41-12+deb13u6
# or later.
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install --yes --no-install-recommends --only-upgrade libc6 libc-bin \
 && rm -rf /var/lib/apt/lists/*

ARG ENGINE_VERSION
ARG ENGINE_WHEEL_SHA256
ARG SERVER_VERSION
ARG COMMIT
ARG SOURCE=https://github.com/civiqhub/civiqhub-selene
ARG PYTHON_IMAGE

LABEL org.opencontainers.image.title="selene-mcp" \
      org.opencontainers.image.description="MCP server of the SELENE engine: read-only verdicts of the triangle, on aggregates only" \
      org.opencontainers.image.source="${SOURCE}" \
      org.opencontainers.image.documentation="https://civiqhub.github.io/civiqhub-selene/dev/mcp.html" \
      org.opencontainers.image.revision="${COMMIT}" \
      org.opencontainers.image.version="${SERVER_VERSION}" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.vendor="CiviqHub SAS" \
      org.opencontainers.image.base.name="${PYTHON_IMAGE}" \
      io.civiqhub.selene.engine-version="${ENGINE_VERSION}" \
      io.civiqhub.selene.engine-wheel-sha256="${ENGINE_WHEEL_SHA256}"

# No package manager is needed at run time; the user owns nothing in the image.
RUN python -m pip uninstall --yes --quiet pip \
 && groupadd --system --gid 10001 selene \
 && useradd --system --uid 10001 --gid 10001 --no-create-home --home-dir /nonexistent \
      --shell /usr/sbin/nologin selene

COPY --from=build /opt/selene /opt/selene

# In a container the server speaks streamable HTTP on every interface: set SELENE_MCP_TOKEN
# and SELENE_MCP_ALLOWED_HOSTS before publishing its port beyond the machine (docs/mcp.md).
ENV PATH=/opt/selene/bin:${PATH} \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TMPDIR=/tmp \
    SELENE_MCP_TRANSPORT=http \
    SELENE_MCP_HOST=0.0.0.0 \
    SELENE_MCP_PORT=8765

WORKDIR /app
USER 10001:10001
EXPOSE 8765
STOPSIGNAL SIGTERM
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/healthz', timeout=4)"]
CMD ["selene-mcp"]
