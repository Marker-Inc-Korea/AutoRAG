FROM node:24-bookworm AS node
FROM oven/bun:1.4.2 AS bun
FROM ubuntu:26.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
	&& apt-get install --no-install-recommends --yes bash ca-certificates git tar \
	&& rm -rf /var/lib/apt/lists/*

ARG TARGETARCH

# The live E2E starts a shared im-not-llm embedding daemon (`minsync serve` is a compatible launcher) and every index runs through the `minsync` CLI, so the image must carry it on
# PATH; nothing in the run installs it. This image downloads the x86_64 asset only, so it is amd64 (the default
# QA_PLATFORM) and any other architecture fails here instead of at run time. Keep the version in step with
# MINSYNC_VERSION in src/minsync/installer.ts; the sha256 is the release asset digest. MinSync 0.8.3 needs
# glibc 2.35 or newer from the base image.
ARG MINSYNC_VERSION=0.8.3
ARG MINSYNC_SHA256=10d0c3141a00a755434273121b88badc90e2fd48f750c4ea2ae0e19b9e04b3be
RUN set -eu; \
	if [ "${TARGETARCH:-amd64}" != "amd64" ]; then \
		echo "This image installs the MinSync x86_64 build only, not ${TARGETARCH}; build it with QA_PLATFORM=linux/amd64" >&2; \
		exit 1; \
	fi; \
	apt-get update; \
	apt-get install --no-install-recommends --yes curl; \
	mkdir -p /tmp/minsync; \
	curl -fsSL -o /tmp/minsync/minsync.tar.gz "https://github.com/NomaDamas/MinSync/releases/download/v${MINSYNC_VERSION}/minsync-v${MINSYNC_VERSION}-x86_64-unknown-linux-gnu.tar.gz"; \
	echo "${MINSYNC_SHA256}  /tmp/minsync/minsync.tar.gz" | sha256sum -c -; \
	tar -xzf /tmp/minsync/minsync.tar.gz -C /usr/local/bin minsync; \
	chmod 0755 /usr/local/bin/minsync; \
	apt-get purge --yes --auto-remove curl; \
	rm -rf /tmp/minsync /var/lib/apt/lists/*

COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=bun /usr/local/bin/bun /usr/local/bin/bun

WORKDIR /workspace

CMD ["bash"]
