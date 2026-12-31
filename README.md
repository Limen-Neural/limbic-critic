# limbic-critic

[![CI](https://github.com/Limen-Neural/limbic-critic/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Limen-Neural/limbic-critic/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/Limen-Neural/limbic-critic/graph/badge.svg)](https://codecov.io/gh/Limen-Neural/limbic-critic)
[![Maintainability](https://qlty.sh/gh/Limen-Neural/projects/limbic-critic/maintainability.svg)](https://qlty.sh/gh/Limen-Neural/projects/limbic-critic)
[![CodeFactor](https://www.codefactor.io/repository/github/limen-neural/limbic-critic/badge)](https://www.codefactor.io/repository/github/limen-neural/limbic-critic)
[![crates.io](https://img.shields.io/crates/v/limbic-critic)](https://crates.io/crates/limbic-critic)
[![CodeRabbit Reviews](https://img.shields.io/coderabbit/prs/github/Limen-Neural/limbic-critic?label=CodeRabbit%20Reviews)](https://coderabbit.ai/)
[![SonarQube Quality Gate](https://sonarcloud.io/api/project_badges/measure?project=Limen-Neural_limbic-critic&metric=alert_status)](https://sonarcloud.io/dashboard?id=Limen-Neural_limbic-critic)
[![CodeScene Average Code Health](https://codescene.io/projects/85251/status-badges/average-code-health?component-name=Limbic-critic)](https://codescene.io/projects/85251/architecture/biomarkers?component=Limbic-critic)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](#license)

Reward-shaping and modulator-mapping primitive for SNNs: map an environment
objective into a local `ModulatorVector`. This is **not** a full actor–critic,
learned value function, or RL training framework.

## Mission

`limbic-critic` turns a scalar observation (plus optional risk / stress /
surprise signals) into constrained neuromodulator concentrations. Downstream
plasticity rules such as `neuromod::rm_stdp` can consume those scalars — but
this crate does **not** depend on `neuromod`. Convert `ModulatorVector` →
`NeuroModulators` in [plasticity-lab](https://github.com/Limen-Neural/plasticity-lab)
(the bridge) or in your application.

## API stability

`limbic-critic` is pre-1.0 and follows Cargo's SemVer conventions: patch
releases (`0.x.y`) are compatible fixes, while breaking changes require a
minor release (`0.x.0`).

`ModulatorVector` is `#[non_exhaustive]`. Construct it with
`ModulatorVector::new(...)` for the four canonical channels or
`ModulatorVector::default()` plus public-field assignment; do not rely on
struct literals or functional-update syntax, and use `..` in struct patterns.
`new` is intended to keep its four-channel signature as fields are added;
future fields use documented defaults. New fields may be added without
breaking those construction paths, but removing or renaming fields, or
changing a field's meaning or range, remains breaking. `CriticError`,
`CriticField`, and `NonFiniteKind` are also `#[non_exhaustive]`, so match
them with a wildcard arm.

**What “TD” means here:** `TDCritic` keeps an exponential
moving average of *successive objective deltas* (`objective − prev_objective`).
That EMA is `tanh`-mapped into dopamine; `|delta|.tanh()` becomes acetylcholine.
It is **not** a learned `V(s)` / advantage estimator and does not run an
actor–critic loop.

**Architecture (condensed):**

* **Environment trait** — abstract interface for any measurable external system
  (simulation score, trading PnL, LLM loss, etc.)
* **Critics (shapers)** — `SimpleCritic` clamps the current observation;
  `TDCritic` maps an EMA of objective deltas into signed dopamine. If
  finite objectives overflow the `f32` update, `assess` and `try_assess`
  recompute it in `f64` and saturate only the final EMA. `try_assess` rejects
  non-finite inputs or stored state without updating the critic.
  `assess` preserves IEEE behavior for NaN and ±∞ inputs. A non-finite
  objective can poison later steps until `TDCritic::reset`. The
  `prev_objective` and `ema_reward` getters expose that stored state.
* **Modulator mapping** — constrained `f32` fields for dopamine (shaped
  reward / delta), serotonin (risk/volatility), acetylcholine (surprise /
  |delta|), and norepinephrine (stress/telemetry)

**MSRV:** Rust 1.85 (`rust-version` in `Cargo.toml`; CI tests it in the `msrv` job). CI Build & Test runs on Linux, macOS, and Windows.

## Getting Started

Once 0.4 is published on [crates.io](https://crates.io/crates/limbic-critic), install it with:

```bash
cargo add limbic-critic@0.4
```

To track unreleased changes instead, depend on the git repository:

```toml
[dependencies]
limbic-critic = { git = "https://github.com/Limen-Neural/limbic-critic" }
```

Run the generic environment example:

```bash
cargo run --example generic_environment
```

## `no_std` support

`limbic-critic` builds without the standard library for embedded SNN
targets (bare-metal Cortex-M / RISC-V MCUs and other `no_std` systems),
while the default build continues to link `std` and use the system `tanh`.

`f32::tanh` (which `TDCritic` uses for dopamine and acetylcholine) has no
`core` equivalent, so a `no_std` build enables the optional `libm`
dependency as its math provider. Error types implement
`core::error::Error` (stable since Rust 1.81), so `CriticError` and
`InvalidAlpha` behave identically with and without `std`.

| Feature | Default | Role |
|---------|---------|------|
| `std`   | on      | `f32::tanh` from the system math library |
| `libm`  | off     | `libm::tanhf` for builds without `std` |

When both features are enabled, `std` takes precedence and `TDCritic`
uses `f32::tanh`. The default build has no runtime dependencies beyond
the standard library.

### Migrating from 0.3.0

If you used `default-features = false` in 0.3.0, you must now select a
`tanh` provider. For standard-library targets, remove that setting to
restore the default `std` feature. For `no_std` targets, enable only
`libm` in your `Cargo.toml`. To use the development version:

```toml
[dependencies.limbic-critic]
git = "https://github.com/Limen-Neural/limbic-critic"
default-features = false
features = ["libm"]
```

For the 0.4 release on crates.io:

```toml
[dependencies]
limbic-critic = { version = "0.4", default-features = false, features = ["libm"] }
```

Or add the same release with Cargo:

```bash
cargo add limbic-critic@0.4 --no-default-features --features libm
```

With neither feature enabled, compilation fails with a provider error.
CI checks this diagnostic, cross-builds `thumbv7em-none-eabihf`, lints
the `no_std` configuration, and runs the full host test suite against the
`libm` math path, so both `tanh` providers stay numerically
indistinguishable at the suite's `1e-6` tolerance.

## Ecosystem

| Layer | Role | Crate / repo |
|-------|------|----------------|
| Application | Implements `Environment` for your domain | your app / adapters |
| **limbic-critic** | Reward-shaping primitive: `SimpleCritic` / `TDCritic` → local `ModulatorVector` | [limbic-critic](https://github.com/Limen-Neural/limbic-critic) |
| Bridge | Maps `ModulatorVector` → neuromod `NeuroModulators` | [plasticity-lab](https://github.com/Limen-Neural/plasticity-lab) |
| Plasticity | Consumes modulators in `rm_stdp` | [neuromod](https://github.com/Limen-Neural/neuromod) |

Sibling crates live under the [Limen-Neural](https://github.com/Limen-Neural)
organization. This crate does **not** take Cargo dependencies on those
siblings; integration happens in application or bridge crates.

## Scope and Ownership Boundaries

See the [full boundary matrix](https://github.com/Limen-Neural/limbic-critic/blob/main/docs/BOUNDARY_MATRIX.md)
(LIM-9 / [GH#9](https://github.com/Limen-Neural/limbic-critic/issues/9)).

**Owns:**

* Reward shaping / modulator mapping (`SimpleCritic`, `TDCritic`)
* The `Environment` trait
* Local `ModulatorVector` output structure

**Does not own:**

* Actor–critic loops, policy gradients, or learned value networks
* Training loops or SNN model definitions
* Domain-specific rewards (mining, trading, games)
* Environment implementations (belong in apps/adapters)
* Neuromodulator dynamics / decay (upstream SNN crates)
* Conversion of `ModulatorVector` → `neuromod::NeuroModulators` (bridge:
  `plasticity-lab`)

**Forbidden:**

* Inter-repo Cargo dependencies on sibling crates such as `neuromod`,
  `plasticity-lab`, or other SNN primitives (keeps the crate modular and
  decoupled)

## Development

```bash
cargo check
cargo test
cargo clippy --all-targets --all-features -- -D warnings
cargo fmt --check

# Coverage (the exact invocation the coverage workflow runs)
cargo install cargo-llvm-cov cargo-nextest
cargo llvm-cov nextest --all-features --profile ci --lcov --output-path lcov.info
# HTML report: cargo llvm-cov --all-features --html
```

[`CONTRIBUTING.md`](https://github.com/Limen-Neural/limbic-critic/blob/main/CONTRIBUTING.md) carries the authoritative pre-PR check
list, including the `cargo package` content assertions that CI gates on.

These development commands, hygiene improvements, test assertions, MSRV
declaration, artifact cleanup, and Codecov integration were contributed by the
following GitHub issues (bundled as beads lc-r97 / PR #28):

* [GH-16](https://github.com/Limen-Neural/limbic-critic/issues/16): Remove tracked CI log artifacts
* [GH-17](https://github.com/Limen-Neural/limbic-critic/issues/17): Remove unused serde dependency
* [GH-18](https://github.com/Limen-Neural/limbic-critic/issues/18): Add serotonin/volatility assertions for critic assess()
* [GH-24](https://github.com/Limen-Neural/limbic-critic/issues/24): Add rust-version MSRV to Cargo.toml
* [GH-27](https://github.com/Limen-Neural/limbic-critic/issues/27): Add Codecov coverage reporting (cargo-llvm-cov + badge)

## License

Licensed under either of

* Apache License, Version 2.0 ([LICENSE-APACHE-2.0](https://github.com/Limen-Neural/limbic-critic/blob/main/LICENSE-APACHE-2.0) or [Apache-2.0](http://www.apache.org/licenses/LICENSE-2.0))
* MIT license ([LICENSE-MIT](https://github.com/Limen-Neural/limbic-critic/blob/main/LICENSE-MIT) or [MIT](http://opensource.org/licenses/MIT))

at your option.
