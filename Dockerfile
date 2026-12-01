# syntax=docker/dockerfile:1

FROM rust:1-slim-bookworm AS builder
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends pkg-config && rm -rf /var/lib/apt/lists/*

COPY Cargo.toml Cargo.lock* ./
RUN mkdir -p src/bin && \
    echo 'pub fn placeholder() {}' > src/lib.rs && \
    echo 'fn main() {}' > src/main.rs && \
    echo 'fn main() {}' > src/bin/bench.rs && \
    cargo build --release --bin kv-routed && \
    rm -rf src

COPY src ./src
RUN cargo build --release --bin kv-routed

FROM gcr.io/distroless/cc-debian12:nonroot
COPY --from=builder /app/target/release/kv-routed /usr/local/bin/kv-routed
USER 65532:65532
EXPOSE 8080 9090
ENTRYPOINT ["/usr/local/bin/kv-routed"]
