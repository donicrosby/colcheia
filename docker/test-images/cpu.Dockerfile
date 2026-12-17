# Build stage: the pinned toolchain compiles the detector crate's test
# binaries from the repository sources; the fetch and the compile run at
# image build time with the network on.
FROM rust:1.98.1-slim-bookworm@sha256:ff521445a372125ed4f76e1453a1f8098f2d05332d1601d30db1c1f62757e730 AS build

RUN apt-get update \
    && apt-get install --no-install-recommends --yes g++ git jq \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /repo
COPY . .

RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/usr/local/cargo/git \
    cargo test --no-run --locked -p colcheia-voice-activity \
        --message-format=json > /tmp/test-binaries.json \
    && install -d /tests \
    && jq -r 'select(.reason == "compiler-artifact" and .executable != null) | "\(.target.name) \(.executable)"' /tmp/test-binaries.json \
        | while read -r name executable; do cp "$executable" "/tests/$name"; done

# The test profile carries full debug information; the shipped binaries keep
# only the dynamic symbols the loader needs.
RUN strip --strip-unneeded /tests/*

# Final stage: Debian's official slim base carries the C library the
# compiled test binaries link against; the toolchain, the sources and the
# build tree stay in the build stage.
FROM debian:bookworm-slim@sha256:e67eeead736ff7bbe258ef088bff683635c561b1fcfefad0806c1df4ab49ce0e AS tests

RUN groupadd --gid 1000 tester \
    && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash tester

COPY --from=build /tests /tests

WORKDIR /repo
USER tester
ENTRYPOINT []
CMD ["bash"]
