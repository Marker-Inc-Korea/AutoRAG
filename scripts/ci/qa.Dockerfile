FROM node:24-bookworm AS node
FROM oven/bun:1.4.2 AS bun
FROM ubuntu:26.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
	&& apt-get install --no-install-recommends --yes bash ca-certificates git tar \
	&& rm -rf /var/lib/apt/lists/*

COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=bun /usr/local/bin/bun /usr/local/bin/bun

ARG TARGETARCH
ARG MINSYNC_VERSION
ARG MINSYNC_SHA256=""

COPY install-minsync.mjs /tmp/install-minsync.mjs
RUN MINSYNC_VERSION="${MINSYNC_VERSION}" MINSYNC_SHA256="${MINSYNC_SHA256}" TARGETARCH="${TARGETARCH}" node /tmp/install-minsync.mjs \
	&& rm -f /tmp/install-minsync.mjs

WORKDIR /workspace

CMD ["bash"]
