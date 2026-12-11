# syntax=docker/dockerfile:1
#
# Image of selene-bench, built from the folder bench/ only (its own build context):
#
#   docker build --build-arg COMMIT=$(git rev-parse HEAD) --tag selene-bench:candidate bench
#
# The build installs the locked runtime (requirements.lock, checked by its hashes, wheels
# only) and copies the package: nothing else is fetched or built. The final stage also
# upgrades libc6 and libc-bin from the Debian security archive, the only access to a
# package index of the build. The image runs as the
# non-root user 10001 on a read-only root file system; it holds no secret and no data. Its
# one secret, the password of the read-only Prometheus credential, is a mounted file.

# Python 3.13, Debian slim, pinned by the digest of its manifest list (as the service).
ARG PYTHON_IMAGE=docker.io/library/python:3.13-slim@sha256:7249d5587b78209a006dc4a3b5340678f84ea729239193aa559962cd8c1fce50

FROM ${PYTHON_IMAGE} AS build

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_INPUT=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY requirements.lock /build/requirements.lock
RUN python -m venv --without-pip /opt/bench \
 && python -m pip --python /opt/bench/bin/python install --no-deps --only-binary=:all: \
      --require-hashes -r /build/requirements.lock \
 && python -m pip --python /opt/bench/bin/python check

FROM ${PYTHON_IMAGE}

# glibc: Debian security fix for CVE-2026-136270 (DSA-6693-1), not yet in the pinned base
# image. Remove this block when the digest above ships libc6 and libc-bin 2.41-12+deb13u6
# or later.
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install --yes --no-install-recommends --only-upgrade libc6 libc-bin \
 && rm -rf /var/lib/apt/lists/*

ARG COMMIT=unknown
ARG SOURCE=https://github.com/civiqhub/civiqhub-selene
ARG PYTHON_IMAGE

LABEL org.opencontainers.image.title="selene-bench" \
      org.opencontainers.image.description="Live audit of the deployed SELENE services" \
      org.opencontainers.image.source="${SOURCE}" \
      org.opencontainers.image.revision="${COMMIT}" \
      org.opencontainers.image.version="0.2.2" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.vendor="CiviqHub SAS" \
      org.opencontainers.image.base.name="${PYTHON_IMAGE}"

RUN python -m pip uninstall --yes --quiet pip \
 && groupadd --system --gid 10001 bench \
 && useradd --system --uid 10001 --gid 10001 --no-create-home --home-dir /nonexistent \
      --shell /usr/sbin/nologin bench

COPY --from=build /opt/bench /opt/bench
COPY src/selene_bench /app/selene_bench

ENV PATH=/opt/bench/bin:${PATH} \
    PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
USER 10001:10001
EXPOSE 8080
STOPSIGNAL SIGTERM
CMD ["python", "-m", "selene_bench"]
