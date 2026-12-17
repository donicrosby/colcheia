FROM rust:1.98.1-slim-bookworm@sha256:ff521445a372125ed4f76e1453a1f8098f2d05332d1601d30db1c1f62757e730 AS tests

RUN rustup component add rustfmt clippy \
    && apt-get update \
    && apt-get install --no-install-recommends --yes g++ git \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 1000 tester \
    && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash tester

WORKDIR /repo
USER tester

ENTRYPOINT []
CMD ["bash"]
