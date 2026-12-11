default:
  just --list --list-submodules

check: check-format check-test check-doc check-features

check-format:
  cargo fmt --all -- --check

check-clippy:
  cargo clippy --workspace --all-targets -- -D warnings

check-test:
  cargo test --workspace
  cargo hack -p latrust-ml-kem test --feature-powerset --exclude-features cuda

test-cuda:
  cargo test --locked --release -p latrust-ml-kem --features cuda

test-simd:
  RUSTFLAGS="-C target-feature=+avx2,+avx512f" cargo test --locked --release -p latrust-ml-kem

bench-simd:
  RUSTFLAGS="-C target-feature=+avx2,+avx512f" cargo test --locked --release -p latrust-ml-kem --lib -- --ignored --exact benchmarks::benchmark --nocapture

bench-cuda:
  RUSTFLAGS="-C target-cpu=native" cargo test --locked --release -p latrust-ml-kem --features cuda --lib -- --ignored --exact benchmarks::benchmark --nocapture

check-doc:
  RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

check-features:
  RUSTFLAGS="-D warnings" cargo hack check \
    --workspace \
    --feature-powerset \
    --exclude-features cuda \
    --no-dev-deps
  RUSTFLAGS="-D warnings" cargo hack check \
    --workspace \
    --target thumbv7em-none-eabi \
    --feature-powerset \
    --exclude-features std,default,cuda \
    --no-dev-deps
