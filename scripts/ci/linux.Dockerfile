FROM eclipse-temurin:17-jre-jammy AS jre
FROM oven/bun:1.4.2 AS bun
FROM node:24-bookworm

ENV JAVA_HOME=/opt/java/openjdk
ENV PATH="${JAVA_HOME}/bin:${PATH}"
COPY --from=jre /opt/java/openjdk /opt/java/openjdk
COPY --from=bun /usr/local/bin/bun /usr/local/bin/bun

USER node
WORKDIR /workspace

CMD ["bash", "scripts/ci/linux.sh"]
