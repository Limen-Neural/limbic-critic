# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `TDCritic` observability and recovery (RM-2065): read-only
  `alpha()`, `prev_objective()`, and `ema_reward()`; a `Debug` impl that
  prints those raw values; and `reset()`, which restores
  `prev_objective` and `ema_reward` to `0.0` while keeping `alpha`.
  `reset()` is the escape from the absorbing NaN / ±∞ state the
  compatibility `assess` path can store after a non-finite objective.
- `reuse` CI job running `fsfe/reuse-action` so REUSE/SPDX licensing
  regressions fail the build. (RM-2060)
- `no_std` support (RM-2068 / GH#89): the crate now builds without `std`
  for embedded SNN targets. `std` becomes a default-on cargo feature, so
  the default published build is unchanged (same `f32::tanh` numerics).
  Migration note: a manifest with `default-features = false` was
  previously a no-op (the crate had no features); such consumers must
  now enable `std` explicitly or use `libm` on `no_std` targets — a
  guided compile error explains the choice. `no_std` builds enable the
  new optional `libm` dependency for the same `tanh` math (`f32::tanh`
  is not in `core` at MSRV 1.85). Error types now implement
  `core::error::Error` (the trait `std::error` re-exports, so existing
  `std` code is unaffected). Enabling neither feature is a guided
  compile error. CI gains a `no_std` job: `thumbv7em-none-eabihf`
  cross-build, `no_std`-configuration clippy, and the host test suite
  run against the `libm` math path; the `msrv` job additionally builds
  and tests the `no_std` configuration on the declared MSRV.

### Changed

- Pinned development, CI and coverage to Rust **1.100.1**. The minimum
  supported version remains **1.85** (GH#98).
- Marked `ModulatorVector` `#[non_exhaustive]` and added
  `ModulatorVector::new(dopamine, serotonin, acetylcholine,
  norepinephrine)` for explicit construction (RM-2064 / GH#86). This is a
  breaking API change targeted at 0.4.0: downstream struct literals and
  functional-update syntax must migrate to `new` or `Default` plus
  public-field assignment, while exhaustive struct patterns must use `..` or
  field access. `new` remains the four-channel constructor as fields are
  added. Existing fields, `Default`, and critic outputs are unchanged.
- Lowered the declared MSRV (`rust-version`) from **1.99.0** to **1.85**
  (the edition-2024 floor), decoupling it from the 1.99.0 dev toolchain.
  Non-breaking. CI gains an `msrv` job that builds and tests on the
  `rust-version` value, and the pin check now verifies the dev toolchain
  pins agree and that README/CONTRIBUTING state the same MSRV. (GH#83)
- Internal critic domain types (`Objective`, `Volatility`, `Surprise`,
  `Stress`, `TdError`, `EmaReward`, `Alpha`, and private observation
  structs) replace bare `f32` argument lists in `src/critic.rs`. Public
  signatures, clamp ranges, and IEEE `assess` / checked `try_assess`
  behavior are unchanged. (LIM-1491)
- Raised the pinned Rust toolchain / MSRV from **1.98.1** to **1.99.0**
  in lockstep across `rust-version`, `rust-toolchain.toml`, and the
  CI/coverage workflows. (LIM-1510, GH#84)

### Fixed

- `TDCritic` now recomputes overflowing finite updates in `f64` and saturates
  only the final EMA at `±f32::MAX` (LIM-1622 / GH#112). This prevents
  `try_assess` from reversing dopamine by clipping the delta too early and
  `assess` from storing infinity and producing NaN on later steps. Ordinary
  `f32` updates and handling of explicit NaN and ±∞ inputs are unchanged.

### Security

- Supply-chain gate (RM-2066 / GH#87): a new `Audit` workflow runs
  `cargo deny check` (RustSec advisories, licenses, bans, sources) against
  `deny.toml` on every PR, on `main`, and weekly. Policy: MIT / Apache-2.0
  licenses only, crates.io as the only source, no wildcard requirements,
  no duplicate versions, yanked and unmaintained crates fail.
- `Cargo.lock` is now tracked, so the lockfile shipped in the crates.io
  tarball and scanned by `cargo deny` is the reviewed one (the `package`
  job and the audit run use `--locked`). Library consumers still resolve
  their own versions; this does not change downstream builds.
- Dependabot (`.github/dependabot.yml`) opens weekly grouped bumps for the
  SHA-pinned GitHub Actions and the Cargo lockfile. Bare SHA pins gained
  `# vX.Y.Z` comments, and the `Swatinem/rust-cache` pins move to the
  `v2.9.3` release commit (the `ci.yml` pin did not resolve to any commit
  in the upstream repository).

## [0.3.0] - 2026-09-16

### Added

- `CriticError` / `CriticField` / `NonFiniteKind` and a checked assessment
  path: `SimpleCritic::try_assess` and `TDCritic::try_assess`. Non-finite
  (NaN or ±∞) observations return a field-specific error. `TDCritic`
  validates computed TD-error and EMA intermediates **before** committing
  `prev_objective` or the delta EMA, so a failed call cannot poison later
  valid output. Successful vectors are finite and lie in the documented
  per-critic ranges. Extreme finite values still follow the existing
  clamp / `tanh` policy (overflow-scale finite TD deltas saturate to
  `±f32::MAX` rather than failing).
- CI `Build & Test` job now matrices `ubuntu-latest`, `macos-latest`, and `windows-latest` (`fail-fast: false`); `cargo fmt --check` and `cargo doc` stay Linux-only, and `cargo package` stays on ubuntu-latest.
- `docs/ARCHITECTURE.md` codifying the neuromorphic/SNN scope contract: the
  canonical `Environment → Critic → ModulatorVector → plasticity/SNN` flow,
  owns/does-not-own lists, the modulator vocabulary with per-critic clamp
  ranges, and the dependency contract (semantic interop with `neuromod` /
  `plasticity-lab`, zero runtime dependencies, sibling Cargo dependencies
  forbidden). (GH#58)
- Closed-by-default crates.io package surface: root-anchored
  `[package].include` allowlist plus a `cargo package` CI job that diffs
  `cargo package --list` against the exact approved inventory (GH#72).
  Unknown future local/agent/tool directories are excluded by
  construction; `CONTRIBUTING.md` stays repo-only.
- Focused unit tests for SimpleCritic clamps, TD dopamine sign, ACh `|td|.tanh()`, and zero/negative objectives.
- `.github/workflows/linear-release.yml` modeled on synaptic-mesh: sync GitHub into Linear Releases **0.3.0** on main, complete on `vMAJOR.MINOR.PATCH` tags, serialize push/tag runs (`cancel-in-progress: false`). Uses org secret `LINEAR_ACCESS_KEY`. (GH-56)
- SonarQube Cloud analysis workflow and `sonar-project.properties` (requires the `SONAR_TOKEN` repository secret; the scan is skipped on fork PRs and when the token is absent) (GH-56).
- `CONTRIBUTING.md` with a neuromorphic relevance gate (five review
  questions) so future changes preserve the crate's SNN/neuromodulatory
  identity instead of drifting into a generic RL/ML framework (#59).
- `.github/pull_request_template.md` with a scope checklist derived from
  the relevance gate and a CI-matching verification checklist.

### Changed

- `SimpleCritic::assess` and `TDCritic::assess` keep their documented IEEE
  `f32` passthrough for compatibility (NaN auxiliary signals stay NaN; a
  non-finite `TDCritic` objective still poisons `prev_objective` / the
  EMA). New callers — and any caller that must not absorb NaN into critic
  state — should migrate to `try_assess`. The two paths agree on finite
  observations when `TDCritic` state is already finite. After a
  compatibility `assess` has stored a non-finite `prev_objective` or
  EMA, a later finite `try_assess` returns `CriticError` rather than
  matching `assess`.
- Pin Rust **1.98.1** in lockstep across `rust-version`, `rust-toolchain.toml`, and CI/coverage workflows.
- Position the crate as a reward-shaping / modulator-mapping primitive (not a full actor–critic).
- Cargo.toml publish metadata: authors, homepage, documentation, docs.rs, keywords (`rl` → `reward-shaping`).
- Migrate self-referencing repository URLs (`Cargo.toml`, `REUSE.toml`, `README.md`, Codecov slug) from `rmems/limbic-critic` to the canonical `Limen-Neural/limbic-critic` home following the GitHub repository transfer (#60).

### Fixed

- `TDCritic::new(alpha)` now returns `Result<TDCritic, InvalidAlpha>` and accepts only `alpha` in `(0, 1]`.

### Removed

- Stopped tracking `.beads/` (stale local issue-tracker state; it stays gitignored and is already excluded from the published crate).
- Qodana Cloud scan (`qodana-rust` + token workflow); membership expired. Clippy and Codecov remain.

## [0.2.0] - 2026-07-16

### Added

- GitHub Actions CI workflow (fmt, clippy, build, test)
- Codecov coverage reporting (cargo-llvm-cov) and badge
- Qodana static analysis CI
- Dual MIT/Apache-2.0 license files and SPDX headers on Rust sources
- `docs/BOUNDARY_MATRIX.md` documenting crate ownership boundaries
- `examples/generic_environment.rs` domain-agnostic example
- Local `ModulatorVector` type replacing sibling neuromod dependency (PR #29)
- SimpleCritic acetylcholine derived from `Environment::surprise` (PR #30)

### Changed

- Rust edition 2021 → 2024
- Declared MSRV `rust-version = "1.85"`
- Critic output field `cortisol` → `norepinephrine`; wire `Environment::volatility()` → serotonin

### Removed

- Legacy mining/Qubic/Dynex documentation references
- Unused `serde` dependency
- Tracked CI log artifacts from the repository