# Build stage: the pinned toolchain compiles the detector crate's test
# binaries from the repository sources; the fetch and the compile run at
# image build time with the network on.
FROM rust:1.100.1-slim-bookworm@sha256:47145dcd375f5f2a29b245a79009b5a341c6001cf42e9bff5f5e5ab9f4abf16a AS build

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
FROM debian:bookworm-slim@sha256:8fc23199a66929a35c183c2592c022cd5a99f07fd512fc0e1b9cee4b7329fe2c AS tests

RUN groupadd --gid 1000 tester \
    && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash tester

COPY --from=build /tests /tests

WORKDIR /repo
USER tester
ENTRYPOINT []
CMD ["bash"]
