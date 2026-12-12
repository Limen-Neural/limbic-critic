// SPDX-License-Identifier: MIT OR Apache-2.0

//! Reward-shaping critics: map an [`Environment`] observation into a
//! [`ModulatorVector`].
//!
//! These types are **modulator-mapping primitives**, not a full actor–critic
//! or a learned value function. Two shapers are provided:
//!
//! - [`SimpleCritic`] — stateless clamp of the immediate objective and
//!   optional environment signals.
//! - [`TDCritic`] — stateful mapper of successive objective *deltas*
//!   (`objective − prev_objective`): dopamine is derived from the EMA of
//!   those deltas; acetylcholine is derived from the raw absolute objective
//!   delta before the EMA update. “TD” here means that delta, not
//!   `r + γV(s′) − V(s)`.
//!
//! # Quick start
//!
//! ```rust
//! use limbic_critic::{Environment, SimpleCritic, TDCritic, ModulatorVector};
//!
//! /// Minimal stub environment used only for documentation examples.
//! struct StubEnv {
//!     objective: f32,
//!     surprise: f32,
//! }
//!
//! impl Environment for StubEnv {
//!     fn objective(&self) -> f32 {
//!         self.objective
//!     }
//!     fn surprise(&self) -> f32 {
//!         self.surprise
//!     }
//! }
//!
//! let env = StubEnv {
//!     objective: 0.75,
//!     surprise: 0.3,
//! };
//!
//! // Stateless mapping: dopamine ∈ [0, 1], ACh from Environment::surprise
//! let simple: ModulatorVector = SimpleCritic::assess(&env);
//! assert!((0.0..=1.0).contains(&simple.dopamine));
//! assert_eq!(simple.acetylcholine, 0.3);
//!
//! // Temporal-difference critic: dopamine ∈ [-1, 1] after tanh of EMA(TD)
//! let mut td = TDCritic::new(0.1).expect("alpha in (0, 1]");
//! let first = td.assess(&env);
//! assert!((-1.0..=1.0).contains(&first.dopamine));
//!
//! // Checked path: reject NaN / ±∞ before producing modulators or
//! // committing TDCritic state. Prefer this when observations may be invalid.
//! let checked = SimpleCritic::try_assess(&env).expect("finite observation");
//! assert_eq!(checked.dopamine, simple.dopamine);
//! ```
//!
//! # Finite observations
//!
//! [`SimpleCritic::try_assess`] and [`TDCritic::try_assess`] reject NaN and
//! ±∞ on every channel they read, and [`TDCritic::try_assess`] does not
//! update `prev_objective` / the TD-error EMA unless the whole assessment
//! succeeds. Successful vectors are finite and lie in the documented
//! per-critic ranges.
//!
//! The compatibility [`SimpleCritic::assess`] / [`TDCritic::assess`]
//! methods preserve IEEE behavior for non-finite inputs. NaN auxiliary
//! signals stay NaN, and a non-finite `TDCritic` objective poisons subsequent
//! state. New callers should use `try_assess`.

use crate::environment::Environment;
use crate::error::{CriticError, CriticField, require_finite};
use crate::modulators::ModulatorVector;

// With both features enabled, std supplies tanh and libm is used only by
// parity tests. Mark the optional dependency as intentional for Cargo.
#[cfg(all(feature = "std", feature = "libm"))]
use libm as _;

/// `tanh` provider for the TD mappings.
///
/// `f32::tanh` is `std`-only (float transcendentals are not in `core` at
/// MSRV 1.85), so `no_std` builds take the same math from the optional
/// `libm` dependency instead. The two providers agree within the test
/// suite's `1e-6` tolerance (see the parity test in `tests` below);
/// building without either provider is a guided compile error at the
/// crate root.
#[cfg(feature = "std")]
#[inline]
fn tanh(x: f32) -> f32 {
    x.tanh()
}

#[cfg(all(not(feature = "std"), feature = "libm"))]
#[inline]
fn tanh(x: f32) -> f32 {
    libm::tanhf(x)
}

/// Raw objective used by both critics. Private so the public `f32` contract
/// stays put while CodeScene sees a domain argument instead of a bare float.
#[derive(Debug, Clone, Copy)]
struct Objective(f32);

/// [`Environment::volatility`], mapped to serotonin.
#[derive(Debug, Clone, Copy)]
struct Volatility(f32);

/// [`Environment::surprise`], mapped to acetylcholine by [`SimpleCritic`] only.
#[derive(Debug, Clone, Copy)]
struct Surprise(f32);

/// [`Environment::stress`], mapped to norepinephrine.
#[derive(Debug, Clone, Copy)]
struct Stress(f32);

/// Successive objective delta (`objective − prev_objective`). Not a learned
/// `r + γV(s′) − V(s)` backup.
#[derive(Debug, Clone, Copy)]
struct TdError(f32);

/// EMA of successive [`TdError`] values.
#[derive(Debug, Clone, Copy)]
struct EmaReward(f32);

/// EMA learning rate, accepted only in `(0, 1]`.
#[derive(Debug, Clone, Copy)]
struct Alpha(f32);

impl Objective {
    fn raw(self) -> f32 {
        self.0
    }
}

impl Volatility {
    fn raw(self) -> f32 {
        self.0
    }
}

impl Surprise {
    fn raw(self) -> f32 {
        self.0
    }
}

impl Stress {
    fn raw(self) -> f32 {
        self.0
    }
}

impl TdError {
    fn raw(self) -> f32 {
        self.0
    }
}

impl EmaReward {
    fn raw(self) -> f32 {
        self.0
    }
}

impl Alpha {
    fn raw(self) -> f32 {
        self.0
    }

    /// `NaN` and infinities fail the comparison and are rejected.
    fn validated(alpha: f32) -> Result<Self, InvalidAlpha> {
        if alpha > 0.0 && alpha <= 1.0 {
            Ok(Self(alpha))
        } else {
            Err(InvalidAlpha)
        }
    }
}

/// The four channels [`SimpleCritic`] reads, kept together so mapping
/// helpers do not take a run of bare `f32`s.
#[derive(Debug, Clone, Copy)]
struct SimpleObservation {
    objective: Objective,
    volatility: Volatility,
    surprise: Surprise,
    stress: Stress,
}

impl SimpleObservation {
    /// Compatibility read order: objective, stress, volatility, surprise.
    /// Interior-mutable [`Environment`] impls depend on that sequence.
    fn read_compat(env: &impl Environment) -> Self {
        let objective = Objective(env.objective());
        let stress = Stress(env.stress());
        let volatility = Volatility(env.volatility());
        let surprise = Surprise(env.surprise());
        Self {
            objective,
            volatility,
            surprise,
            stress,
        }
    }

    /// Checked read order: objective, volatility, surprise, stress.
    fn try_read(env: &impl Environment) -> Result<Self, CriticError> {
        let objective = Objective(require_finite(env.objective(), CriticField::Objective)?);
        let volatility = Volatility(require_finite(env.volatility(), CriticField::Volatility)?);
        let surprise = Surprise(require_finite(env.surprise(), CriticField::Surprise)?);
        let stress = Stress(require_finite(env.stress(), CriticField::Stress)?);
        Ok(Self {
            objective,
            volatility,
            surprise,
            stress,
        })
    }

    fn into_modulators(self) -> ModulatorVector {
        // Positive objective -> dopamine; non-positive (and NaN) -> nothing.
        let dopamine = if self.objective.raw() > 0.0 {
            self.objective.raw().clamp(0.0, 1.0)
        } else {
            0.0
        };

        ModulatorVector {
            dopamine,
            serotonin: self.volatility.raw().clamp(0.0, 1.0),
            acetylcholine: self.surprise.raw().clamp(0.0, 1.0),
            norepinephrine: self.stress.raw().clamp(0.0, 1.0),
        }
    }
}

/// Channels [`TDCritic`] reads. Surprise is absent: acetylcholine comes from
/// the objective delta, matching the historical `assess` path.
#[derive(Debug, Clone, Copy)]
struct TdObservation {
    objective: Objective,
    volatility: Volatility,
    stress: Stress,
}

impl TdObservation {
    /// Compatibility read order is objective, stress, then volatility.
    fn read_objective(env: &impl Environment) -> Objective {
        Objective(env.objective())
    }

    fn read_aux_compat(env: &impl Environment) -> (Volatility, Stress) {
        let stress = Stress(env.stress());
        let volatility = Volatility(env.volatility());
        (volatility, stress)
    }

    /// Checked read order: objective, volatility, stress.
    fn try_read(env: &impl Environment) -> Result<Self, CriticError> {
        let objective = Objective(require_finite(env.objective(), CriticField::Objective)?);
        let volatility = Volatility(require_finite(env.volatility(), CriticField::Volatility)?);
        let stress = Stress(require_finite(env.stress(), CriticField::Stress)?);
        Ok(Self {
            objective,
            volatility,
            stress,
        })
    }

    fn modulators(self, td_error: TdError, ema_reward: EmaReward) -> ModulatorVector {
        ModulatorVector {
            dopamine: tanh(ema_reward.raw()).clamp(-1.0, 1.0),
            serotonin: self.volatility.raw().clamp(0.0, 1.0),
            acetylcholine: tanh(td_error.raw().abs()).clamp(0.0, 1.0),
            norepinephrine: self.stress.raw().clamp(0.0, 1.0),
        }
    }
}

/// A stateless reward-shaping map from the current observation to modulators.
///
/// `SimpleCritic` stores no history and does not estimate a value function.
/// Acetylcholine is read directly from [`Environment::surprise`] and clamped
/// to `[0.0, 1.0]`. Use [`TDCritic`] when acetylcholine should be derived
/// from the absolute objective delta (`abs(td_error).tanh()`).
///
/// # Mapping
///
/// | Field | Source | Range |
/// |-------|--------|-------|
/// | `dopamine` | `env.objective()` if positive, else `0.0` | `[0.0, 1.0]` |
/// | `serotonin` | `env.volatility()` | `[0.0, 1.0]` |
/// | `acetylcholine` | `env.surprise()` | `[0.0, 1.0]` |
/// | `norepinephrine` | `env.stress()` | `[0.0, 1.0]` |
///
/// # Example
///
/// ```rust
/// use limbic_critic::{Environment, SimpleCritic};
///
/// struct StubEnv;
/// impl Environment for StubEnv {
///     fn objective(&self) -> f32 { 0.8 }
///     fn surprise(&self) -> f32 { 0.4 }
/// }
///
/// let mods = SimpleCritic::assess(&StubEnv);
/// assert_eq!(mods.dopamine, 0.8);
/// assert_eq!(mods.acetylcholine, 0.4);
/// ```
pub struct SimpleCritic;

impl SimpleCritic {
    /// Calculate neuromodulator concentrations from the current environment.
    ///
    /// # Dopamine
    ///
    /// Positive [`Environment::objective`] values are clamped to
    /// **`[0.0, 1.0]`**. Negative or zero objectives produce `dopamine = 0.0`
    /// (no negative reward signal).
    ///
    /// # Acetylcholine
    ///
    /// Taken from [`Environment::surprise`] and clamped to **`[0.0, 1.0]`**.
    /// This critic does **not** infer ACh from objective deltas.
    ///
    /// # Other fields
    ///
    /// - `serotonin` ← [`Environment::volatility`] clamped to `[0.0, 1.0]`
    /// - `norepinephrine` ← [`Environment::stress`] clamped to `[0.0, 1.0]`
    ///
    /// # Non-finite observations
    ///
    /// This method is the **compatibility** path: current `f32` behavior is
    /// documented rather than sanitized. Prefer [`try_assess`](Self::try_assess)
    /// when observations may be non-finite — that path returns a field-specific
    /// [`CriticError`] and never produces a non-finite vector.
    ///
    /// - A **NaN** objective is not `> 0.0`, so `dopamine` is `0.0`.
    /// - `+∞` objective clamps to `1.0`; `-∞` is treated as non-positive (`0.0`).
    /// - NaN auxiliary signals (`surprise` / `volatility` / `stress`) pass
    ///   through `clamp` as **NaN** (IEEE: NaN comparisons are false).
    /// - `±∞` auxiliary signals clamp to the nearest bound (`0.0` or `1.0`).
    #[must_use]
    pub fn assess(env: &impl Environment) -> ModulatorVector {
        // Preserve the pre-0.2 read order (objective, stress, volatility,
        // surprise) so Environment impls with interior mutability keep the
        // same side effects as the compatibility path.
        SimpleObservation::read_compat(env).into_modulators()
    }

    /// Checked mapping from a finite observation to modulators.
    ///
    /// Reads every [`Environment`] channel this critic uses (`objective`,
    /// `volatility`, `surprise`, `stress`) and returns
    /// [`CriticError::NonFinite`] on the first non-finite value, in that
    /// order. Extreme **finite** values are still clamped as in
    /// [`assess`](Self::assess):
    /// positive objectives and auxiliary signals saturate at `1.0`;
    /// non-positive objectives yield `dopamine = 0.0`.
    ///
    /// On success every [`ModulatorVector`] field is finite and in
    /// `[0.0, 1.0]`.
    ///
    /// # Errors
    ///
    /// Returns [`CriticError::NonFinite`] naming the failing channel
    /// ([`CriticField::Objective`], [`CriticField::Volatility`],
    /// [`CriticField::Surprise`], or [`CriticField::Stress`]) and whether
    /// the value was NaN or ±∞.
    ///
    /// # Example
    ///
    /// ```rust
    /// use limbic_critic::{CriticField, Environment, NonFiniteKind, SimpleCritic};
    ///
    /// struct InfVol;
    /// impl Environment for InfVol {
    ///     fn objective(&self) -> f32 { 0.2 }
    ///     fn volatility(&self) -> f32 { f32::INFINITY }
    /// }
    ///
    /// let err = SimpleCritic::try_assess(&InfVol).unwrap_err();
    /// assert_eq!(err.field(), CriticField::Volatility);
    /// assert_eq!(err.kind(), NonFiniteKind::PositiveInfinity);
    /// ```
    pub fn try_assess(env: &impl Environment) -> Result<ModulatorVector, CriticError> {
        Ok(SimpleObservation::try_read(env)?.into_modulators())
    }
}

/// A stateful reward-shaping map based on successive objective deltas.
///
/// “TD” here is an exponential moving average (EMA) of
/// `objective − prev_objective`, **not** a learned `V(s)` or actor–critic
/// backup. Dopamine reflects *change* in the raw objective rather than
/// absolute level. Acetylcholine is derived from surprise in that delta
/// (`abs(td_error).tanh()`), not from [`Environment::surprise`].
///
/// # Internal state
///
/// | Field | Meaning |
/// |-------|---------|
/// | `prev_objective` | Objective observed on the previous successful [`assess`](Self::assess) / [`try_assess`](Self::try_assess) call; starts at `0.0`. Read with [`prev_objective`](Self::prev_objective). |
/// | `ema_reward` | EMA of successive TD errors (`objective - prev_objective`); starts at `0.0`. Read with [`ema_reward`](Self::ema_reward). |
/// | `alpha` | EMA learning rate, **enforced** in `(0, 1]` by [`TDCritic::new`]. Higher values weight recent TD errors more heavily. Read with [`alpha`](Self::alpha). [`reset`](Self::reset) restores the other two fields and keeps this one. |
///
/// # Mapping
///
/// | Field | Source | Range |
/// |-------|--------|-------|
/// | `dopamine` | `ema_reward.tanh()` | **`[-1.0, 1.0]`** |
/// | `serotonin` | `env.volatility()` | `[0.0, 1.0]` |
/// | `acetylcholine` | `abs(td_error).tanh()` | `[0.0, 1.0]` |
/// | `norepinephrine` | `env.stress()` | `[0.0, 1.0]` |
///
/// # Finite overflow
///
/// With finite objectives and state, [`assess`](Self::assess) and
/// [`try_assess`](Self::try_assess) use the same `f32` arithmetic. If the
/// delta or EMA overflows, both recompute the delta and weighted sum in
/// `f64` from the original operands. Only the final EMA saturates at
/// `±f32::MAX` before storage. This preserves the sign of a weighted sum
/// that could reverse if the delta were clipped first. An overflowing
/// delta still produces `acetylcholine = 1.0`.
///
/// # Example
///
/// ```rust
/// use limbic_critic::{Environment, TDCritic};
///
/// struct StubEnv(f32);
/// impl Environment for StubEnv {
///     fn objective(&self) -> f32 { self.0 }
/// }
///
/// let mut td = TDCritic::new(0.1).expect("alpha in (0, 1]");
/// let step1 = td.assess(&StubEnv(0.0));
/// let step2 = td.assess(&StubEnv(1.0));
/// // Improvement produces a higher (more positive) dopamine signal.
/// assert!(step2.dopamine > step1.dopamine);
/// ```
pub struct TDCritic {
    prev_objective: Objective,
    ema_reward: EmaReward,
    alpha: Alpha,
}

/// `alpha` supplied to [`TDCritic::new`] was not in `(0, 1]`.
///
/// Rejected values include `0.0`, negatives, values greater than `1.0`,
/// `NaN`, and infinities. Finite values in `(0, 1]` (including `1.0`)
/// are accepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidAlpha;

impl core::fmt::Display for InvalidAlpha {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("TDCritic alpha must be in (0, 1] (finite, greater than 0, at most 1)")
    }
}

impl core::error::Error for InvalidAlpha {}

impl core::fmt::Debug for TDCritic {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TDCritic")
            .field("prev_objective", &self.prev_objective.raw())
            .field("ema_reward", &self.ema_reward.raw())
            .field("alpha", &self.alpha.raw())
            .finish()
    }
}

impl TDCritic {
    /// Create a new TD critic with the given EMA learning rate.
    ///
    /// `alpha` controls how quickly the internal EMA of TD errors adapts:
    ///
    /// - **Small `alpha`** (e.g. `0.05`) — smooth, slow reaction to changes.
    /// - **Large `alpha`** (e.g. `0.5`) — fast tracking of recent TD errors.
    /// - **`alpha = 1.0`** — the EMA follows the latest TD error up to `±f32::MAX`.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidAlpha`] when `alpha` is not in **`(0, 1]`**.
    /// The predicate is `alpha > 0.0 && alpha <= 1.0`, which also rejects
    /// `NaN` and infinities (IEEE comparisons with `NaN` are false).
    ///
    /// Initial state on success:
    /// - `prev_objective = 0.0`
    /// - `ema_reward = 0.0`
    ///
    /// The first [`assess`](Self::assess) call therefore treats the TD error
    /// as `objective - 0.0` (and commits even when the observation is
    /// non-finite).
    ///
    /// For [`try_assess`](Self::try_assess), that `objective - 0.0` baseline
    /// applies only to the first **successful** call. A failed
    /// `try_assess` returns before updating `prev_objective` or
    /// `ema_reward`, so both remain `0.0` until a successful assessment.
    ///
    /// # Example
    ///
    /// ```rust
    /// use limbic_critic::TDCritic;
    ///
    /// let critic = TDCritic::new(0.2).expect("alpha in (0, 1]");
    /// // critic is ready; call assess(&env) on each time step
    /// ```
    pub fn new(alpha: f32) -> Result<Self, InvalidAlpha> {
        Ok(Self {
            prev_objective: Objective(0.0),
            ema_reward: EmaReward(0.0),
            alpha: Alpha::validated(alpha)?,
        })
    }

    /// Returns the configured EMA learning rate.
    ///
    /// Unchanged by [`assess`](Self::assess), [`try_assess`](Self::try_assess),
    /// and [`reset`](Self::reset).
    #[must_use]
    pub fn alpha(&self) -> f32 {
        self.alpha.raw()
    }

    /// Returns the objective stored from the previous assessment.
    ///
    /// Starts at `0.0`. After the compatibility [`assess`](Self::assess) path
    /// sees a non-finite objective, this value may be NaN or ±∞.
    #[must_use]
    pub fn prev_objective(&self) -> f32 {
        self.prev_objective.raw()
    }

    /// Returns the current EMA of successive objective deltas.
    ///
    /// Starts at `0.0` and stays finite for finite objectives. A non-finite
    /// objective passed to [`assess`](Self::assess) can leave this value
    /// NaN or ±∞ until [`reset`](Self::reset).
    #[must_use]
    pub fn ema_reward(&self) -> f32 {
        self.ema_reward.raw()
    }

    /// Restore `prev_objective` and `ema_reward` to their [`new`](Self::new)
    /// values (`0.0`) while keeping `alpha`.
    ///
    /// Use this after the compatibility [`assess`](Self::assess) path has
    /// stored a non-finite objective or EMA. The next assessment then uses
    /// the same `objective − 0.0` baseline as a freshly constructed critic.
    ///
    /// # Example
    ///
    /// ```rust
    /// use limbic_critic::{Environment, TDCritic};
    ///
    /// struct NanEnv;
    /// impl Environment for NanEnv {
    ///     fn objective(&self) -> f32 { f32::NAN }
    /// }
    ///
    /// let mut td = TDCritic::new(0.2).expect("alpha in (0, 1]");
    /// let _ = td.assess(&NanEnv);
    /// assert!(td.prev_objective().is_nan());
    /// td.reset();
    /// assert_eq!(
    ///     (td.alpha(), td.prev_objective(), td.ema_reward()),
    ///     (0.2, 0.0, 0.0)
    /// );
    /// ```
    pub fn reset(&mut self) {
        self.prev_objective = Objective(0.0);
        self.ema_reward = EmaReward(0.0);
    }

    /// Compute the candidate EMA and return the raw delta for acetylcholine.
    /// Even on overflow, tanh(|±∞|) gives the correct acetylcholine of 1.0.
    fn next_step(&self, objective: Objective) -> (TdError, EmaReward) {
        let previous = self.prev_objective.raw();
        let prior_ema = self.ema_reward.raw();
        let delta = objective.raw() - previous;
        let alpha = self.alpha.raw();
        let ema = (1.0 - alpha) * prior_ema + alpha * delta;

        // A positive alpha carries any infinite delta through to the EMA.
        // Preserve f32 rounding on ordinary steps and IEEE propagation for
        // explicitly non-finite objectives or history on the compatibility path.
        let inputs = [objective.raw(), previous, prior_ema];
        if ema.is_finite() || !inputs.into_iter().all(f32::is_finite) {
            return (TdError(delta), EmaReward(ema));
        }

        // Clipping the delta before weighting can reverse the sign of the sum.
        let alpha = f64::from(alpha);
        let full_delta = f64::from(objective.raw()) - f64::from(previous);
        let weighted = (1.0 - alpha) * f64::from(prior_ema) + alpha * full_delta;
        let stored = weighted.clamp(f64::from(f32::MIN), f64::from(f32::MAX));
        (TdError(delta), EmaReward(stored as f32))
    }

    /// Calculate neuromodulator concentrations from the TD error.
    ///
    /// # Algorithm
    ///
    /// 1. `td_error = env.objective() - prev_objective`
    /// 2. Compute `(1 - alpha) * ema_reward + alpha * td_error`. On
    ///    [finite overflow](TDCritic#finite-overflow), weight the full
    ///    delta in `f64` and saturate only the final EMA.
    /// 3. Read `stress` and `volatility` in that order. Store the objective
    ///    and EMA only after both reads succeed.
    /// 4. `dopamine = ema_reward.tanh()`, clamped to **`[-1.0, 1.0]`**.
    /// 5. `acetylcholine = abs(td_error).tanh()`, clamped to `[0.0, 1.0]`.
    /// 6. Clamp `volatility` and `stress` to `[0.0, 1.0]` for serotonin
    ///    and norepinephrine, respectively.
    ///
    /// Unlike [`SimpleCritic::assess`], this method mutates internal state and
    /// can produce **negative dopamine** when recent TD errors are negative
    /// (worsening outcomes).
    ///
    /// # Non-finite observations
    ///
    /// This method is the **compatibility** path: current `f32` behavior is
    /// documented rather than sanitized. Prefer [`try_assess`](Self::try_assess)
    /// when observations may be non-finite. That path returns a field-specific
    /// [`CriticError`] and **does not** update `prev_objective` or `ema_reward`
    /// on failure, so a later valid observation matches a critic that never
    /// saw the invalid sample.
    ///
    /// - A **NaN** objective produces a NaN TD error. `tanh` / `clamp` then
    ///   leave **NaN** dopamine and acetylcholine (NaN comparisons are false).
    ///   The first finite objective replaces the stored NaN, but its delta
    ///   is still NaN because it uses the previous objective. A second
    ///   consecutive finite objective gives acetylcholine two finite
    ///   operands, so it recovers. Dopamine depends on the EMA, which
    ///   carries its NaN forward until [`reset`](Self::reset) clears it.
    ///   [`prev_objective`](Self::prev_objective) and
    ///   [`ema_reward`](Self::ema_reward) expose the stored values.
    /// - A **±∞** objective on a finite EMA produces an infinite TD error.
    ///   `tanh` saturates (`tanh(∞) = 1`, `tanh(-∞) = -1`), so that step's
    ///   dopamine is `±1.0` and acetylcholine is `1.0`.
    /// - After non-finite history, a later finite (or opposite-signed
    ///   infinite) objective can make the EMA `∞ + -∞` or `0 * ∞`, so
    ///   **dopamine becomes NaN**. Acetylcholine still saturates from
    ///   `|td_error|.tanh()` when `td_error` is infinite.
    /// - Same-signed successive infinities (`+∞` then `+∞`, or `-∞` then
    ///   `-∞`) produce `td_error = ∞ − ∞ = NaN`, so **both** dopamine and
    ///   acetylcholine are NaN on that step (ACh does not saturate).
    /// - Auxiliary `volatility` / `stress` follow the same clamp rules as
    ///   [`SimpleCritic::assess`]: NaN stays NaN; infinities clamp to bounds.
    ///
    /// # Parameters
    ///
    /// - `env` — environment providing the current objective (and optional
    ///   stress / volatility signals).
    pub fn assess(&mut self, env: &impl Environment) -> ModulatorVector {
        let objective = TdObservation::read_objective(env);
        let (td_error, ema_reward) = self.next_step(objective);
        // A panicking callback must not advance the baseline for a retry.
        let (volatility, stress) = TdObservation::read_aux_compat(env);
        self.prev_objective = objective;
        self.ema_reward = ema_reward;

        TdObservation {
            objective,
            volatility,
            stress,
        }
        .modulators(td_error, ema_reward)
    }

    /// Checked mapping that rejects non-finite observations without
    /// committing critic state.
    ///
    /// Shared input channels (`objective`, `volatility`, `stress`) are
    /// validated in that order. [`Environment::surprise`] is **not**
    /// read — acetylcholine comes from `|td_error|.tanh()`, matching
    /// [`assess`](Self::assess).
    ///
    /// After validating the observation and stored state, this method
    /// follows the same [finite overflow](TDCritic#finite-overflow) policy
    /// as [`assess`](Self::assess). It weights the full delta before any
    /// saturation and commits the objective and EMA only after success.
    ///
    /// Extreme finite auxiliary signals are clamped to `[0.0, 1.0]` as in
    /// [`assess`](Self::assess). On success dopamine is finite in
    /// `[-1.0, 1.0]` and the other fields are finite in `[0.0, 1.0]`.
    ///
    /// # Errors
    ///
    /// Returns [`CriticError::NonFinite`] for a non-finite input channel or
    /// a non-finite stored `prev_objective` ([`CriticField::TdError`]) or
    /// `ema_reward` ([`CriticField::EmaReward`]). A failed call leaves both
    /// fields unchanged.
    ///
    /// # Example
    ///
    /// ```rust
    /// use limbic_critic::{CriticField, Environment, NonFiniteKind, TDCritic};
    ///
    /// struct NanThenValid {
    ///     objective: f32,
    /// }
    /// impl Environment for NanThenValid {
    ///     fn objective(&self) -> f32 { self.objective }
    /// }
    ///
    /// let mut td = TDCritic::new(0.2).expect("alpha in (0, 1]");
    /// let _ = td.try_assess(&NanThenValid { objective: 0.4 }).unwrap();
    /// let err = td
    ///     .try_assess(&NanThenValid { objective: f32::NAN })
    ///     .unwrap_err();
    /// assert_eq!(err.field(), CriticField::Objective);
    /// assert_eq!(err.kind(), NonFiniteKind::Nan);
    /// // State is unchanged: the next finite step matches a fresh critic
    /// // that only saw the valid samples.
    /// let retry = td.try_assess(&NanThenValid { objective: 0.9 }).unwrap();
    /// let mut control = TDCritic::new(0.2).expect("alpha in (0, 1]");
    /// let _ = control.try_assess(&NanThenValid { objective: 0.4 }).unwrap();
    /// let expected = control.try_assess(&NanThenValid { objective: 0.9 }).unwrap();
    /// assert_eq!(retry, expected);
    /// ```
    pub fn try_assess(&mut self, env: &impl Environment) -> Result<ModulatorVector, CriticError> {
        let observation = TdObservation::try_read(env)?;
        // A previous compatibility call may have stored a non-finite objective or EMA.
        require_finite(self.prev_objective.raw(), CriticField::TdError)?;
        require_finite(self.ema_reward.raw(), CriticField::EmaReward)?;

        let (td_error, ema_reward) = self.next_step(observation.objective);
        let mods = observation.modulators(td_error, ema_reward);
        // The input and history checks exclude NaN and infinity. next_step
        // bounds the EMA, and tanh maps even an overflowing delta to finite ACh.
        debug_assert!(
            mods.dopamine.is_finite()
                && mods.serotonin.is_finite()
                && mods.acetylcholine.is_finite()
                && mods.norepinephrine.is_finite()
        );

        self.prev_objective = observation.objective;
        self.ema_reward = ema_reward;
        Ok(mods)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::NonFiniteKind;
    use std::cell::RefCell;

    struct ConstEnv(f32);

    impl Environment for ConstEnv {
        fn objective(&self) -> f32 {
            self.0
        }
    }

    struct VolatileEnv {
        steps: Vec<f32>,
        index: usize,
    }

    impl VolatileEnv {
        fn new(values: Vec<f32>) -> Self {
            Self {
                steps: values,
                index: 0,
            }
        }
    }

    impl Environment for VolatileEnv {
        fn objective(&self) -> f32 {
            self.steps[self.index]
        }
    }

    #[test]
    fn test_simple_critic_positive_objective() {
        let env = ConstEnv(0.8);
        let mods = SimpleCritic::assess(&env);
        assert_eq!(mods.dopamine, 0.8);
        assert_eq!(mods.norepinephrine, 0.0);
    }

    #[test]
    fn test_simple_critic_negative_objective() {
        let env = ConstEnv(-0.5);
        let mods = SimpleCritic::assess(&env);
        assert_eq!(mods.dopamine, 0.0);
    }

    #[test]
    fn test_simple_critic_clamping() {
        let env = ConstEnv(5.0);
        let mods = SimpleCritic::assess(&env);
        assert_eq!(mods.dopamine, 1.0);
    }

    #[test]
    fn test_simple_critic_stress() {
        struct StressedEnv;
        impl Environment for StressedEnv {
            fn objective(&self) -> f32 {
                0.5
            }
            fn stress(&self) -> f32 {
                0.9
            }
        }
        let mods = SimpleCritic::assess(&StressedEnv);
        assert_eq!(mods.norepinephrine, 0.9);
    }

    #[test]
    fn test_simple_critic_volatility_serotonin() {
        struct SimpleVolatileEnv;
        impl Environment for SimpleVolatileEnv {
            fn objective(&self) -> f32 {
                0.5
            }
            fn volatility(&self) -> f32 {
                0.6
            }
        }
        let mods = SimpleCritic::assess(&SimpleVolatileEnv);
        assert_eq!(mods.serotonin, 0.6);
    }

    #[test]
    fn test_simple_critic_surprise_acetylcholine() {
        struct SurprisingEnv {
            surprise: f32,
        }
        impl Environment for SurprisingEnv {
            fn objective(&self) -> f32 {
                0.5
            }
            fn surprise(&self) -> f32 {
                self.surprise
            }
        }

        let mods = SimpleCritic::assess(&SurprisingEnv { surprise: 0.7 });
        assert_eq!(mods.acetylcholine, 0.7);
    }

    #[test]
    fn test_simple_critic_surprise_acetylcholine_clamping() {
        struct SurprisingEnv(f32);
        impl Environment for SurprisingEnv {
            fn objective(&self) -> f32 {
                0.0
            }
            fn surprise(&self) -> f32 {
                self.0
            }
        }

        assert_eq!(
            SimpleCritic::assess(&SurprisingEnv(-0.2)).acetylcholine,
            0.0
        );
        assert_eq!(SimpleCritic::assess(&SurprisingEnv(1.5)).acetylcholine, 1.0);
    }

    #[test]
    fn test_td_critic_no_change() {
        let env = ConstEnv(0.5);
        let mut td = TDCritic::new(0.1).expect("alpha in (0, 1]");
        let mods = td.assess(&env);
        // First call: td_error = 0.5 - 0.0 = 0.5
        // ema starts at 0.0, so ema = 0.9*0.0 + 0.1*0.5 = 0.05
        // dopamine = 0.05.tanh()
        assert!((mods.dopamine - 0.05f32.tanh()).abs() < 1e-6);
    }

    #[test]
    fn test_td_critic_improvement() {
        let mut td = TDCritic::new(0.1).expect("alpha in (0, 1]");
        let mut env = VolatileEnv::new(vec![0.0, 1.0]);

        let first = td.assess(&env);
        env.index = 1;
        let second = td.assess(&env);

        // Second call has positive improvement
        assert!(second.dopamine > first.dopamine);
    }

    #[test]
    fn test_td_critic_degradation() {
        let mut td = TDCritic::new(0.1).expect("alpha in (0, 1]");
        let mut env = VolatileEnv::new(vec![1.0, 0.0]);

        let first = td.assess(&env);
        env.index = 1;
        let second = td.assess(&env);

        // Second call has negative td_error
        assert!(second.dopamine < first.dopamine);
    }

    #[test]
    fn test_td_critic_surprise() {
        let mut td = TDCritic::new(0.1).expect("alpha in (0, 1]");
        let env = ConstEnv(0.5);

        let mods = td.assess(&env);
        // First td_error = 0.5, acetylcholine = 0.5.abs().tanh()
        assert!((mods.acetylcholine - 0.5f32.tanh()).abs() < 1e-6);
    }

    #[test]
    fn test_td_critic_volatility_serotonin() {
        struct TdVolatileEnv {
            v: f32,
        }
        impl Environment for TdVolatileEnv {
            fn objective(&self) -> f32 {
                0.0
            }
            fn volatility(&self) -> f32 {
                self.v
            }
        }
        let mut td = TDCritic::new(0.1).expect("alpha in (0, 1]");
        let env = TdVolatileEnv { v: 0.6 };
        let mods = td.assess(&env);
        assert_eq!(mods.serotonin, 0.6);
    }

    #[test]
    fn td_critic_rejects_non_positive_or_above_one_alpha() {
        assert!(matches!(TDCritic::new(0.0), Err(InvalidAlpha)));
        assert!(matches!(TDCritic::new(-0.1), Err(InvalidAlpha)));
        assert!(matches!(TDCritic::new(-0.0), Err(InvalidAlpha)));
        assert!(matches!(TDCritic::new(1.0001), Err(InvalidAlpha)));
        assert!(matches!(TDCritic::new(2.0), Err(InvalidAlpha)));
    }

    #[test]
    fn td_critic_rejects_nonfinite_alpha() {
        assert!(matches!(TDCritic::new(f32::NAN), Err(InvalidAlpha)));
        assert!(matches!(TDCritic::new(f32::INFINITY), Err(InvalidAlpha)));
        assert!(matches!(
            TDCritic::new(f32::NEG_INFINITY),
            Err(InvalidAlpha)
        ));
    }

    #[test]
    fn invalid_alpha_display_and_error() {
        assert!(matches!(TDCritic::new(0.0), Err(InvalidAlpha)));
        assert_eq!(
            InvalidAlpha.to_string(),
            "TDCritic alpha must be in (0, 1] (finite, greater than 0, at most 1)"
        );
        let as_error: &dyn std::error::Error = &InvalidAlpha;
        assert!(as_error.source().is_none());
    }

    #[test]
    fn td_critic_accepts_unit_interval_alpha() {
        assert!(TDCritic::new(1.0).is_ok());
        assert!(TDCritic::new(f32::EPSILON).is_ok());
        assert!(TDCritic::new(0.5).is_ok());
    }

    struct AuxEnv {
        objective: f32,
        surprise: f32,
        volatility: f32,
        stress: f32,
    }

    impl Environment for AuxEnv {
        fn objective(&self) -> f32 {
            self.objective
        }
        fn surprise(&self) -> f32 {
            self.surprise
        }
        fn volatility(&self) -> f32 {
            self.volatility
        }
        fn stress(&self) -> f32 {
            self.stress
        }
    }

    #[test]
    fn simple_critic_nonfinite_and_negative_objectives() {
        // NaN / non-positive → dopamine 0 (the `objective > 0` branch).
        assert_eq!(SimpleCritic::assess(&ConstEnv(f32::NAN)).dopamine, 0.0);
        assert_eq!(
            SimpleCritic::assess(&ConstEnv(f32::NEG_INFINITY)).dopamine,
            0.0
        );
        assert_eq!(SimpleCritic::assess(&ConstEnv(-1.5)).dopamine, 0.0);
        assert_eq!(SimpleCritic::assess(&ConstEnv(0.0)).dopamine, 0.0);
        // +∞ clamps to 1.0
        assert_eq!(SimpleCritic::assess(&ConstEnv(f32::INFINITY)).dopamine, 1.0);
    }

    #[test]
    fn simple_critic_nonfinite_aux_signals_follow_clamp() {
        let nan = SimpleCritic::assess(&AuxEnv {
            objective: 0.2,
            surprise: f32::NAN,
            volatility: f32::NAN,
            stress: f32::NAN,
        });
        assert!(nan.acetylcholine.is_nan());
        assert!(nan.serotonin.is_nan());
        assert!(nan.norepinephrine.is_nan());

        let inf = SimpleCritic::assess(&AuxEnv {
            objective: 0.2,
            surprise: f32::INFINITY,
            volatility: f32::NEG_INFINITY,
            stress: f32::INFINITY,
        });
        assert_eq!(inf.acetylcholine, 1.0);
        assert_eq!(inf.serotonin, 0.0);
        assert_eq!(inf.norepinephrine, 1.0);
    }

    #[test]
    fn td_critic_nan_objective_propagates_through_td() {
        let mut td = TDCritic::new(0.1).expect("alpha in (0, 1]");
        let mods = td.assess(&ConstEnv(f32::NAN));
        assert!(mods.dopamine.is_nan());
        assert!(mods.acetylcholine.is_nan());
    }

    #[test]
    fn td_critic_infinite_objective_saturates_tanh() {
        let mut td = TDCritic::new(1.0).expect("alpha in (0, 1]");
        let pos = td.assess(&ConstEnv(f32::INFINITY));
        assert_eq!(pos.dopamine, 1.0);
        assert_eq!(pos.acetylcholine, 1.0);

        let mut td = TDCritic::new(1.0).expect("alpha in (0, 1]");
        let neg = td.assess(&ConstEnv(f32::NEG_INFINITY));
        assert_eq!(neg.dopamine, -1.0);
        assert_eq!(neg.acetylcholine, 1.0);
    }

    #[test]
    fn td_critic_infinite_history_then_finite_yields_nan_dopamine() {
        let mut td = TDCritic::new(1.0).expect("alpha in (0, 1]");
        let _ = td.assess(&ConstEnv(f32::INFINITY));
        // td_error = finite - ∞ = -∞; ACh saturates, but EMA is 0*∞ + 1*(-∞) → NaN.
        let after = td.assess(&ConstEnv(0.0));
        assert!(after.dopamine.is_nan());
        assert_eq!(after.acetylcholine, 1.0);
    }

    #[test]
    fn td_critic_acetylcholine_recovers_before_dopamine_after_nan() {
        let mut td = TDCritic::new(0.25).unwrap();
        for objective in [f32::NAN, 0.0] {
            let mods = td.assess(&ConstEnv(objective));
            assert!(mods.acetylcholine.is_nan() && mods.dopamine.is_nan());
        }

        let recovered = td.assess(&ConstEnv(1.0));
        assert!((recovered.acetylcholine - 1.0f32.tanh()).abs() < 1e-6);
        assert!(recovered.dopamine.is_nan() && td.ema_reward().is_nan());

        td.reset();
        let mut fresh = TDCritic::new(0.25).unwrap();
        assert_eq!(td.assess(&ConstEnv(1.0)), fresh.assess(&ConstEnv(1.0)));
    }

    #[test]
    fn td_critic_overflow_does_not_clear_nan_ema() {
        let mut td = TDCritic::new(0.1).expect("alpha in (0, 1]");
        let _ = td.assess(&ConstEnv(f32::NAN));
        let after = td.assess(&ConstEnv(f32::MAX));
        assert!(after.dopamine.is_nan());
        assert!(after.acetylcholine.is_nan());

        // The next delta overflows, but the earlier NaN must still propagate.
        let overflow = td.assess(&ConstEnv(f32::MIN));
        assert!(overflow.dopamine.is_nan());
        assert_eq!(overflow.acetylcholine, 1.0);
    }

    #[test]
    fn td_critic_getters_report_initial_state() {
        let td = TDCritic::new(0.25).expect("alpha in (0, 1]");
        assert_eq!(
            (td.alpha(), td.prev_objective(), td.ema_reward()),
            (0.25, 0.0, 0.0)
        );
    }

    #[test]
    fn td_critic_debug_prints_raw_state() {
        let td = TDCritic::new(0.25).expect("alpha in (0, 1]");
        assert_eq!(
            format!("{td:?}"),
            "TDCritic { prev_objective: 0.0, ema_reward: 0.0, alpha: 0.25 }"
        );
    }

    #[test]
    fn td_critic_getters_follow_a_finite_assessment() {
        let mut td = TDCritic::new(0.25).expect("alpha in (0, 1]");
        let _ = td.assess(&ConstEnv(1.0));
        assert_eq!(td.prev_objective(), 1.0);
        assert!(td.ema_reward().is_finite() && td.ema_reward() > 0.0);
    }

    #[test]
    fn td_critic_reset_clears_nan_history_and_keeps_alpha() {
        let mut td = TDCritic::new(0.25).expect("alpha in (0, 1]");
        let _ = td.assess(&ConstEnv(f32::NAN));
        td.reset();
        assert_eq!(
            (td.alpha(), td.prev_objective(), td.ema_reward()),
            (0.25, 0.0, 0.0)
        );
    }

    #[test]
    fn td_critic_assess_nan_is_visible_on_getters() {
        let mut td = TDCritic::new(0.25).expect("alpha in (0, 1]");
        let _ = td.assess(&ConstEnv(f32::NAN));
        assert!(td.prev_objective().is_nan());
        assert!(td.ema_reward().is_nan());
    }

    #[test]
    fn td_critic_reset_matches_a_fresh_critic() {
        let mut poisoned = TDCritic::new(0.25).expect("alpha in (0, 1]");
        let _ = poisoned.assess(&ConstEnv(f32::NAN));
        poisoned.reset();

        let mut fresh = TDCritic::new(0.25).expect("alpha in (0, 1]");
        assert_eq!(
            poisoned.assess(&ConstEnv(0.4)),
            fresh.assess(&ConstEnv(0.4))
        );
    }

    #[test]
    fn td_critic_same_signed_infinities_yield_nan_ach() {
        let mut td = TDCritic::new(1.0).expect("alpha in (0, 1]");
        let _ = td.assess(&ConstEnv(f32::INFINITY));
        // td_error = ∞ − ∞ = NaN; ACh does not saturate.
        let after = td.assess(&ConstEnv(f32::INFINITY));
        assert!(after.dopamine.is_nan());
        assert!(after.acetylcholine.is_nan());
    }

    #[test]
    fn simple_critic_clamps_all_modulator_channels() {
        let high = SimpleCritic::assess(&AuxEnv {
            objective: 8.0,
            surprise: 3.0,
            volatility: 4.0,
            stress: 5.0,
        });
        assert_eq!(high.dopamine, 1.0);
        assert_eq!(high.acetylcholine, 1.0);
        assert_eq!(high.serotonin, 1.0);
        assert_eq!(high.norepinephrine, 1.0);

        let low = SimpleCritic::assess(&AuxEnv {
            objective: -2.0,
            surprise: -0.5,
            volatility: -1.0,
            stress: -3.0,
        });
        assert_eq!(low.dopamine, 0.0);
        assert_eq!(low.acetylcholine, 0.0);
        assert_eq!(low.serotonin, 0.0);
        assert_eq!(low.norepinephrine, 0.0);
    }

    #[test]
    fn simple_critic_zero_objective_is_no_dopamine() {
        let mods = SimpleCritic::assess(&AuxEnv {
            objective: 0.0,
            surprise: 0.25,
            volatility: 0.4,
            stress: 0.1,
        });
        assert_eq!(mods.dopamine, 0.0);
        assert_eq!(mods.acetylcholine, 0.25);
        assert_eq!(mods.serotonin, 0.4);
        assert_eq!(mods.norepinephrine, 0.1);
    }

    #[test]
    fn td_critic_dopamine_positive_on_objective_improvement() {
        let mut td = TDCritic::new(0.5).expect("alpha in (0, 1]");
        let baseline = td.assess(&ConstEnv(0.2));
        let improved = td.assess(&ConstEnv(0.9));
        assert!(
            improved.dopamine > baseline.dopamine,
            "improvement should raise dopamine ({baseline:?} -> {improved:?})"
        );
        assert!(improved.dopamine > 0.0);
    }

    #[test]
    fn td_critic_acetylcholine_is_abs_td_tanh() {
        let mut td = TDCritic::new(0.3).expect("alpha in (0, 1]");
        // First assess seeds prev_objective = 0.4; td_error = 0.4.
        let first = td.assess(&ConstEnv(0.4));
        assert!((first.acetylcholine - 0.4f32.abs().tanh()).abs() < 1e-6);

        // Drop to -0.6: td_error = -1.0; ACh = tanh(1.0), independent of sign.
        let drop = td.assess(&ConstEnv(-0.6));
        assert!((drop.acetylcholine - 1.0f32.tanh()).abs() < 1e-6);

        let mut td_up = TDCritic::new(0.3).expect("alpha in (0, 1]");
        let _ = td_up.assess(&ConstEnv(0.4));
        let rise = td_up.assess(&ConstEnv(1.4)); // td_error = +1.0
        assert!((rise.acetylcholine - drop.acetylcholine).abs() < 1e-6);
    }

    #[cfg(feature = "libm")]
    #[test]
    fn libm_tanh_matches_std_within_suite_tolerance() {
        // The no_std configuration (std off, libm on) maps dopamine and
        // acetylcholine through libm::tanhf while the rest of this suite
        // asserts against f32::tanh at 1e-6, so the two providers must
        // agree at that tolerance everywhere the TD mappings can reach —
        // including exact saturation at ±∞ and NaN propagation. The
        // cases run through one loop (CodeScene large-assertion gate).
        let grid = [
            -8.0, -4.0, -1.0, -0.5, -0.25, -1e-3, 0.0, 1e-3, 0.25, 0.5, 1.0, 4.0, 8.0,
        ];
        let cases = grid
            .iter()
            .copied()
            .chain([f32::INFINITY, f32::NEG_INFINITY, f32::NAN]);
        for x in cases {
            if x.is_nan() {
                assert!(libm::tanhf(x).is_nan());
            } else if x.is_infinite() {
                assert_eq!(libm::tanhf(x), x.tanh(), "mismatch at {x}");
            } else {
                assert!((libm::tanhf(x) - x.tanh()).abs() < 1e-6, "mismatch at {x}");
            }
        }
    }

    #[test]
    fn td_critic_negative_and_zero_objectives() {
        let mut td = TDCritic::new(1.0).expect("alpha in (0, 1]");
        // alpha = 1: EMA equals the latest delta. First call: 0.0 - 0.0 = 0.
        let zero = td.assess(&ConstEnv(0.0));
        assert!((zero.dopamine - 0.0f32.tanh()).abs() < 1e-6);
        assert!((zero.acetylcholine - 0.0f32.tanh()).abs() < 1e-6);

        // Worsening into negative territory: td_error = -0.8.
        let worse = td.assess(&ConstEnv(-0.8));
        assert!(worse.dopamine < 0.0);
        assert!((worse.dopamine - (-0.8f32).tanh()).abs() < 1e-6);
        assert!((worse.acetylcholine - 0.8f32.tanh()).abs() < 1e-6);

        // Recovery toward zero is still an improvement: td_error = +0.8.
        let recover = td.assess(&ConstEnv(0.0));
        assert!(recover.dopamine > 0.0);
        assert!((recover.dopamine - 0.8f32.tanh()).abs() < 1e-6);
    }

    #[test]
    fn td_critic_alpha_one_tracks_latest_delta_only() {
        let mut td = TDCritic::new(1.0).expect("alpha in (0, 1]");
        let _ = td.assess(&ConstEnv(2.0));
        let second = td.assess(&ConstEnv(2.5));
        // td_error = 0.5; alpha = 1 ⇒ ema = 0.5; dopamine = tanh(0.5).
        assert!((second.dopamine - 0.5f32.tanh()).abs() < 1e-6);
    }

    fn checked_assess(td: &mut TDCritic, env: &ConstEnv) -> ModulatorVector {
        td.try_assess(env).unwrap()
    }

    #[test]
    fn td_overflow_weights_the_full_delta_before_rounding() {
        for assess in [checked_assess, TDCritic::assess] {
            for m in [f32::MAX, f32::MIN] {
                let mut td = TDCritic::new(0.1).unwrap();
                for objective in [-m, -m, 0.0, m] {
                    assess(&mut td, &ConstEnv(objective));
                }

                // The delta is -2m. Clipping it to -m reverses dopamine.
                let alpha = f64::from(td.alpha());
                let expected =
                    (1.0 - alpha) * f64::from(td.ema_reward()) - 2.0 * alpha * f64::from(m);
                let step = assess(&mut td, &ConstEnv(-m));
                assert_eq!((step.dopamine, step.acetylcholine), (-m.signum(), 1.0));
                assert_eq!(
                    (td.prev_objective(), td.ema_reward()),
                    (-m, expected as f32)
                );

                let next = assess(&mut td, &ConstEnv(0.0));
                assert_eq!(next.dopamine, m.signum());
                assert_eq!(td.ema_reward(), 0.9 * expected as f32 + 0.1 * m);
            }
        }
    }

    #[test]
    fn td_overflow_saturates_only_the_stored_ema_and_allows_recovery() {
        for assess in [TDCritic::assess, checked_assess] {
            for m in [f32::MAX, f32::MIN] {
                let mut td = TDCritic::new(1.0).unwrap();
                assess(&mut td, &ConstEnv(m));
                let step = assess(&mut td, &ConstEnv(-m));
                assert_eq!((step.dopamine, step.acetylcholine), (-m.signum(), 1.0));
                assert_eq!((td.prev_objective(), td.ema_reward()), (-m, -m));

                let next = assess(&mut td, &ConstEnv(0.0));
                assert_eq!(next.dopamine, m.signum());
                assert_eq!((td.prev_objective(), td.ema_reward()), (0.0, m));
            }
        }
    }

    #[test]
    fn td_overflow_preserves_checked_rollback_and_reset() {
        let mut td = TDCritic::new(1.0).unwrap();
        td.assess(&ConstEnv(f32::MAX));
        let invalid = AuxEnv {
            objective: f32::MIN,
            stress: f32::NAN,
            ..finite_env()
        };
        assert_eq!(
            td.try_assess(&invalid).unwrap_err().field(),
            CriticField::Stress
        );
        assert_eq!((td.prev_objective(), td.ema_reward()), (f32::MAX, f32::MAX));

        td.assess(&ConstEnv(f32::MIN));
        assert_eq!(td.try_assess(&ConstEnv(0.0)).unwrap().dopamine, 1.0);
        td.reset();
        assert_eq!(
            (td.alpha(), td.prev_objective(), td.ema_reward()),
            (1.0, 0.0, 0.0)
        );
        assert_eq!(td.try_assess(&ConstEnv(0.25)).unwrap().dopamine, tanh(0.25));
    }

    fn finite_env() -> AuxEnv {
        AuxEnv {
            objective: 0.4,
            surprise: 0.1,
            volatility: 0.2,
            stress: 0.3,
        }
    }

    fn assert_non_finite(err: CriticError, field: CriticField, kind: NonFiniteKind) {
        assert_eq!(err.field(), field);
        assert_eq!(err.kind(), kind);
    }

    fn assert_simple_bounds(mods: ModulatorVector) {
        assert!(mods.dopamine.is_finite() && (0.0..=1.0).contains(&mods.dopamine));
        assert!(mods.serotonin.is_finite() && (0.0..=1.0).contains(&mods.serotonin));
        assert!(mods.acetylcholine.is_finite() && (0.0..=1.0).contains(&mods.acetylcholine));
        assert!(mods.norepinephrine.is_finite() && (0.0..=1.0).contains(&mods.norepinephrine));
    }

    fn assert_td_bounds(mods: ModulatorVector) {
        assert!(mods.dopamine.is_finite() && (-1.0..=1.0).contains(&mods.dopamine));
        assert!(mods.serotonin.is_finite() && (0.0..=1.0).contains(&mods.serotonin));
        assert!(mods.acetylcholine.is_finite() && (0.0..=1.0).contains(&mods.acetylcholine));
        assert!(mods.norepinephrine.is_finite() && (0.0..=1.0).contains(&mods.norepinephrine));
    }

    #[test]
    fn try_assess_rejects_nan_ema_even_after_the_objective_is_finite_again() {
        let mut td = TDCritic::new(1.0).unwrap();
        td.assess(&ConstEnv(f32::INFINITY));
        td.assess(&ConstEnv(0.0)); // 0 * ∞ poisons the EMA.
        let err = td.try_assess(&ConstEnv(0.5)).unwrap_err();
        assert_non_finite(err, CriticField::EmaReward, NonFiniteKind::Nan);
        assert_eq!(td.prev_objective(), 0.0);
        assert!(td.ema_reward().is_nan());
    }

    fn non_finite_cases() -> [(f32, NonFiniteKind); 3] {
        [
            (f32::NAN, NonFiniteKind::Nan),
            (f32::INFINITY, NonFiniteKind::PositiveInfinity),
            (f32::NEG_INFINITY, NonFiniteKind::NegativeInfinity),
        ]
    }

    #[test]
    fn try_assess_rejects_each_simple_channel_independently() {
        for (value, kind) in non_finite_cases() {
            let mut env = finite_env();
            env.objective = value;
            assert_non_finite(
                SimpleCritic::try_assess(&env).unwrap_err(),
                CriticField::Objective,
                kind,
            );

            env = finite_env();
            env.volatility = value;
            assert_non_finite(
                SimpleCritic::try_assess(&env).unwrap_err(),
                CriticField::Volatility,
                kind,
            );

            env = finite_env();
            env.surprise = value;
            assert_non_finite(
                SimpleCritic::try_assess(&env).unwrap_err(),
                CriticField::Surprise,
                kind,
            );

            env = finite_env();
            env.stress = value;
            assert_non_finite(
                SimpleCritic::try_assess(&env).unwrap_err(),
                CriticField::Stress,
                kind,
            );
        }
    }

    #[test]
    fn try_assess_rejects_each_td_shared_channel_independently() {
        for (value, kind) in non_finite_cases() {
            let mut env = finite_env();
            env.objective = value;
            let mut td = TDCritic::new(0.1).expect("alpha in (0, 1]");
            assert_non_finite(
                td.try_assess(&env).unwrap_err(),
                CriticField::Objective,
                kind,
            );

            env = finite_env();
            env.volatility = value;
            let mut td = TDCritic::new(0.1).expect("alpha in (0, 1]");
            assert_non_finite(
                td.try_assess(&env).unwrap_err(),
                CriticField::Volatility,
                kind,
            );

            env = finite_env();
            env.stress = value;
            let mut td = TDCritic::new(0.1).expect("alpha in (0, 1]");
            assert_non_finite(td.try_assess(&env).unwrap_err(), CriticField::Stress, kind);
        }
    }

    #[test]
    fn try_assess_shared_channel_errors_match_between_critics() {
        for (value, kind) in non_finite_cases() {
            let cases = [
                (
                    AuxEnv {
                        objective: value,
                        surprise: 0.1,
                        volatility: 0.2,
                        stress: 0.3,
                    },
                    CriticField::Objective,
                ),
                (
                    AuxEnv {
                        objective: 0.4,
                        surprise: 0.1,
                        volatility: value,
                        stress: 0.3,
                    },
                    CriticField::Volatility,
                ),
                (
                    AuxEnv {
                        objective: 0.4,
                        surprise: 0.1,
                        volatility: 0.2,
                        stress: value,
                    },
                    CriticField::Stress,
                ),
            ];
            for (env, field) in cases {
                let simple = SimpleCritic::try_assess(&env).unwrap_err();
                let td = TDCritic::new(0.25)
                    .expect("alpha in (0, 1]")
                    .try_assess(&env)
                    .unwrap_err();
                assert_eq!(simple, td);
                assert_non_finite(simple, field, kind);
            }
        }
    }

    #[test]
    fn try_assess_td_ignores_nonfinite_surprise() {
        let env = AuxEnv {
            objective: 0.4,
            surprise: f32::NAN,
            volatility: 0.2,
            stress: 0.3,
        };
        let mut td = TDCritic::new(0.1).expect("alpha in (0, 1]");
        let mods = td.try_assess(&env).expect("surprise is not a TD input");
        assert_td_bounds(mods);
        assert!(SimpleCritic::try_assess(&env).is_err());
    }

    #[test]
    fn try_assess_reports_first_nonfinite_channel_in_documented_order() {
        let all_bad = AuxEnv {
            objective: f32::NAN,
            surprise: f32::INFINITY,
            volatility: f32::NEG_INFINITY,
            stress: f32::NAN,
        };
        assert_eq!(
            SimpleCritic::try_assess(&all_bad).unwrap_err().field(),
            CriticField::Objective
        );

        let aux_bad = AuxEnv {
            objective: 0.1,
            surprise: f32::NAN,
            volatility: f32::INFINITY,
            stress: f32::NAN,
        };
        assert_eq!(
            SimpleCritic::try_assess(&aux_bad).unwrap_err().field(),
            CriticField::Volatility
        );
        let mut td = TDCritic::new(0.1).expect("alpha in (0, 1]");
        assert_eq!(
            td.try_assess(&aux_bad).unwrap_err().field(),
            CriticField::Volatility
        );
    }

    #[test]
    fn try_assess_invalid_sample_does_not_poison_td_or_simple_output() {
        let valid = finite_env();
        let retry = AuxEnv {
            objective: 0.85,
            surprise: 0.15,
            volatility: 0.25,
            stress: 0.05,
        };

        let invalid_envs = [
            AuxEnv {
                objective: f32::NAN,
                surprise: 0.1,
                volatility: 0.2,
                stress: 0.3,
            },
            AuxEnv {
                objective: 0.4,
                surprise: 0.1,
                volatility: f32::INFINITY,
                stress: 0.3,
            },
            AuxEnv {
                objective: 0.4,
                surprise: 0.1,
                volatility: 0.2,
                stress: f32::NEG_INFINITY,
            },
        ];

        for invalid in invalid_envs {
            let mut observed = TDCritic::new(0.2).expect("alpha in (0, 1]");
            let mut control = TDCritic::new(0.2).expect("alpha in (0, 1]");
            assert_eq!(
                observed.try_assess(&valid).unwrap(),
                control.try_assess(&valid).unwrap()
            );
            let simple_err = SimpleCritic::try_assess(&invalid).unwrap_err();
            let td_err = observed.try_assess(&invalid).unwrap_err();
            assert_eq!(simple_err, td_err);
            assert_eq!(
                observed.try_assess(&retry).unwrap(),
                control.try_assess(&retry).unwrap()
            );
            assert_simple_bounds(SimpleCritic::try_assess(&retry).unwrap());
        }
    }

    #[test]
    fn try_assess_td_surprise_nan_does_not_diverge_from_control() {
        let valid = finite_env();
        let surprise_nan = AuxEnv {
            objective: 0.4,
            surprise: f32::NAN,
            volatility: 0.2,
            stress: 0.3,
        };
        let retry = AuxEnv {
            objective: 0.9,
            surprise: 0.0,
            volatility: 0.2,
            stress: 0.3,
        };

        let mut observed = TDCritic::new(0.2).expect("alpha in (0, 1]");
        let mut control = TDCritic::new(0.2).expect("alpha in (0, 1]");
        assert_eq!(
            observed.try_assess(&valid).unwrap(),
            control.try_assess(&valid).unwrap()
        );
        // Surprise is ignored, so this *is* a valid TD step and both critics take it.
        assert_eq!(
            observed.try_assess(&surprise_nan).unwrap(),
            control.try_assess(&surprise_nan).unwrap()
        );
        assert_eq!(
            observed.try_assess(&retry).unwrap(),
            control.try_assess(&retry).unwrap()
        );
    }

    #[test]
    fn try_assess_extreme_finite_values_are_clamped() {
        let high = AuxEnv {
            objective: f32::MAX,
            surprise: f32::MAX,
            volatility: 1.0e30,
            stress: 8.0,
        };
        let simple_high = SimpleCritic::try_assess(&high).unwrap();
        assert_eq!(simple_high.dopamine, 1.0);
        assert_eq!(simple_high.acetylcholine, 1.0);
        assert_eq!(simple_high.serotonin, 1.0);
        assert_eq!(simple_high.norepinephrine, 1.0);

        let low = AuxEnv {
            objective: f32::MIN,
            surprise: -1.0e20,
            volatility: f32::MIN,
            stress: -0.25,
        };
        let simple_low = SimpleCritic::try_assess(&low).unwrap();
        assert_eq!(simple_low.dopamine, 0.0);
        assert_eq!(simple_low.acetylcholine, 0.0);
        assert_eq!(simple_low.serotonin, 0.0);
        assert_eq!(simple_low.norepinephrine, 0.0);

        let mut td = TDCritic::new(0.1).expect("alpha in (0, 1]");
        let first = td.try_assess(&high).unwrap();
        assert_td_bounds(first);
        assert_eq!(first.serotonin, 1.0);
        assert_eq!(first.norepinephrine, 1.0);
        assert_eq!(first.acetylcholine, 1.0);
        assert_eq!(first.dopamine, 1.0);

        // The delta overflows f32, but its weighted contribution still fits.
        let opposite = AuxEnv {
            objective: f32::MIN,
            surprise: 0.0,
            volatility: 0.0,
            stress: 0.0,
        };
        let second = td.try_assess(&opposite).unwrap();
        assert_td_bounds(second);
        assert_eq!(second.dopamine, -1.0);
        assert_eq!(second.acetylcholine, 1.0);

        let modest = td.try_assess(&finite_env()).unwrap();
        assert_td_bounds(modest);
    }

    #[test]
    fn try_assess_matches_assess_on_finite_inputs() {
        let samples = [
            finite_env(),
            AuxEnv {
                objective: -2.0,
                surprise: 1.5,
                volatility: -0.4,
                stress: 0.0,
            },
            AuxEnv {
                objective: 0.0,
                surprise: 0.25,
                volatility: 0.4,
                stress: 0.1,
            },
        ];
        for env in samples {
            assert_eq!(
                SimpleCritic::assess(&env),
                SimpleCritic::try_assess(&env).unwrap()
            );
        }

        let sequence = [0.0, 0.4, -0.2, 1.2, 0.8];
        let mut via_assess = TDCritic::new(0.3).expect("alpha in (0, 1]");
        let mut via_try = TDCritic::new(0.3).expect("alpha in (0, 1]");
        let (mut prev, mut ema) = (0.0_f32, 0.0_f32);
        for objective in sequence {
            let env = ConstEnv(objective);
            assert_eq!(via_assess.assess(&env), via_try.try_assess(&env).unwrap());
            // Widening even ordinary updates would change the f32 rounding.
            ema = 0.7 * ema + 0.3 * (objective - prev);
            prev = objective;
            assert_eq!((via_assess.ema_reward(), via_try.ema_reward()), (ema, ema));
        }
    }

    #[test]
    fn try_assess_nan_intermediate_from_poisoned_assess_state() {
        let mut td = TDCritic::new(0.1).expect("alpha in (0, 1]");
        let _ = td.assess(&ConstEnv(f32::NAN));
        let err = td.try_assess(&ConstEnv(0.5)).unwrap_err();
        assert_eq!(err.field(), CriticField::TdError);
        assert_eq!(err.kind(), NonFiniteKind::Nan);
        // Failed try_assess did not overwrite poisoned prev_objective.
        let still = td.try_assess(&ConstEnv(0.25)).unwrap_err();
        assert_eq!(still.field(), CriticField::TdError);
    }

    #[test]
    fn try_assess_rejects_infinite_state_from_poisoned_assess() {
        let mut td = TDCritic::new(1.0).expect("alpha in (0, 1]");
        let _ = td.assess(&ConstEnv(f32::INFINITY));
        let err = td.try_assess(&ConstEnv(0.5)).unwrap_err();
        assert_eq!(err.field(), CriticField::TdError);
        assert_eq!(err.kind(), NonFiniteKind::PositiveInfinity);
        // Failed try_assess did not unstick the infinite prev_objective.
        let still = td.try_assess(&ConstEnv(0.25)).unwrap_err();
        assert_eq!(still.field(), CriticField::TdError);
        assert_eq!(still.kind(), NonFiniteKind::PositiveInfinity);
    }

    #[test]
    fn td_assess_preserves_state_when_an_auxiliary_read_panics() {
        struct RetryEnv(Option<CriticField>);
        impl Environment for RetryEnv {
            fn objective(&self) -> f32 {
                f32::MIN
            }
            fn stress(&self) -> f32 {
                assert_ne!(self.0, Some(CriticField::Stress));
                0.0
            }
            fn volatility(&self) -> f32 {
                assert_ne!(self.0, Some(CriticField::Volatility));
                0.0
            }
        }

        for field in [CriticField::Stress, CriticField::Volatility] {
            let mut env = RetryEnv(Some(field));
            let mut td = TDCritic::new(1.0).unwrap();
            td.assess(&ConstEnv(f32::MAX));
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| td.assess(&env)));
            assert!(result.is_err());
            assert_eq!((td.prev_objective(), td.ema_reward()), (f32::MAX, f32::MAX));
            env.0 = None;
            assert_eq!(td.assess(&env).dopamine, -1.0);
        }
    }

    #[test]
    fn assessments_read_environment_channels_in_documented_order() {
        struct OrderEnv {
            calls: RefCell<Vec<&'static str>>,
        }
        impl Environment for OrderEnv {
            fn objective(&self) -> f32 {
                self.calls.borrow_mut().push("objective");
                f32::MIN
            }
            fn volatility(&self) -> f32 {
                self.calls.borrow_mut().push("volatility");
                0.0
            }
            fn surprise(&self) -> f32 {
                self.calls.borrow_mut().push("surprise");
                0.0
            }
            fn stress(&self) -> f32 {
                self.calls.borrow_mut().push("stress");
                0.0
            }
        }

        let simple = OrderEnv {
            calls: RefCell::new(Vec::new()),
        };
        let _ = SimpleCritic::assess(&simple);
        assert_eq!(
            *simple.calls.borrow(),
            ["objective", "stress", "volatility", "surprise"]
        );

        let td_env = OrderEnv {
            calls: RefCell::new(Vec::new()),
        };
        let mut td = TDCritic::new(0.1).expect("alpha in (0, 1]");
        td.assess(&ConstEnv(f32::MAX));
        let _ = td.assess(&td_env);
        assert_eq!(
            *td_env.calls.borrow(),
            ["objective", "stress", "volatility"]
        );

        td_env.calls.borrow_mut().clear();
        td.try_assess(&ConstEnv(f32::MAX)).unwrap();
        td.try_assess(&td_env).unwrap();
        assert_eq!(
            *td_env.calls.borrow(),
            ["objective", "volatility", "stress"]
        );
    }

    #[test]
    fn property_try_assess_outputs_are_finite_and_in_range() {
        let interesting = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
            1.0e-20,
            -1.0e10,
            42.0,
        ];
        for &objective in &interesting {
            for &surprise in &interesting {
                for &volatility in &interesting {
                    for &stress in &interesting {
                        let env = AuxEnv {
                            objective,
                            surprise,
                            volatility,
                            stress,
                        };
                        let simple = SimpleCritic::try_assess(&env).unwrap();
                        assert_simple_bounds(simple);
                    }
                }
            }
        }

        let mut td = TDCritic::new(0.15).expect("alpha in (0, 1]");
        let mut bits: u32 = 0xA5A5_5A5A;
        for _ in 0..400 {
            bits ^= bits << 13;
            bits ^= bits >> 17;
            bits ^= bits << 5;
            let objective = f32::from_bits(bits);
            if !objective.is_finite() {
                continue;
            }
            bits ^= bits << 13;
            bits ^= bits >> 17;
            bits ^= bits << 5;
            let volatility = f32::from_bits(bits);
            if !volatility.is_finite() {
                continue;
            }
            bits ^= bits << 13;
            bits ^= bits >> 17;
            bits ^= bits << 5;
            let stress = f32::from_bits(bits);
            if !stress.is_finite() {
                continue;
            }
            let env = AuxEnv {
                objective,
                surprise: 0.0,
                volatility,
                stress,
            };
            let mods = td.try_assess(&env).unwrap();
            assert_td_bounds(mods);
            let simple = SimpleCritic::try_assess(&env).unwrap();
            assert_simple_bounds(simple);
        }
    }

    #[test]
    fn try_assess_simple_surprise_invalid_does_not_affect_retry() {
        let valid = finite_env();
        let invalid = AuxEnv {
            objective: 0.4,
            surprise: f32::NAN,
            volatility: 0.2,
            stress: 0.3,
        };
        assert_eq!(
            SimpleCritic::try_assess(&invalid).unwrap_err().field(),
            CriticField::Surprise
        );
        assert_eq!(
            SimpleCritic::try_assess(&valid).unwrap(),
            SimpleCritic::assess(&valid)
        );
    }
}
