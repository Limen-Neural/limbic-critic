// SPDX-License-Identifier: MIT OR Apache-2.0

//! Self-checking reward-shaping example with a fixed environment.

use limbic_critic::{Environment, SimpleCritic, TDCritic};

/// A minimal environment that reports a scalar objective and three auxiliary signals.
struct GenericEnv {
    objective: f32,
    volatility: f32,
    surprise: f32,
    stress: f32,
}

impl Environment for GenericEnv {
    fn objective(&self) -> f32 {
        self.objective
    }
    fn volatility(&self) -> f32 {
        self.volatility
    }
    fn surprise(&self) -> f32 {
        self.surprise
    }
    fn stress(&self) -> f32 {
        self.stress
    }
}

pub(crate) fn main() {
    let mut env = GenericEnv {
        objective: 0.75,
        volatility: 0.25,
        surprise: 0.375,
        stress: 0.0625,
    };
    let mods = SimpleCritic::try_assess(&env).expect("finite observation");

    // All four inputs are distinct and already within the clamp range.
    assert_eq!(
        (
            mods.dopamine,
            mods.serotonin,
            mods.acetylcholine,
            mods.norepinephrine,
        ),
        (0.75, 0.25, 0.375, 0.0625),
        "SimpleCritic channels in dopamine, serotonin, acetylcholine, norepinephrine order",
    );
    println!("SimpleCritic: {mods:?}");

    let mut td = TDCritic::new(0.5).expect("alpha in (0, 1]");
    // Starting from zero gives deltas [0.5, 0.125, -0.5]. Averaging
    // each delta with the previous EMA gives [0.25, 0.1875, -0.15625].
    // The table gives tanh(EMA) and tanh(|delta|) rounded to 8 decimal places.
    let steps = [
        (0.5, 0.244_918_66, 0.462_117_16),
        (0.625, 0.185_333_2, 0.124_353),
        (0.125, -0.154_990_73, 0.462_117_16),
    ];
    for (objective, dopamine, acetylcholine) in steps {
        env.objective = objective;
        let mods = td.try_assess(&env).expect("finite observation");
        assert_close("dopamine", objective, mods.dopamine, dopamine);
        assert_close(
            "acetylcholine",
            objective,
            mods.acetylcholine,
            acetylcholine,
        );
        assert_eq!((mods.serotonin, mods.norepinephrine), (0.25, 0.0625));
        println!("TDCritic at {objective}: {mods:?}");
    }
}

fn assert_close(channel: &str, objective: f32, actual: f32, expected: f32) {
    // Allow for rounding the reference values and variation in std/libm f32 tanh.
    const TOLERANCE: f32 = 1e-6;
    assert!(
        (actual - expected).abs() <= TOLERANCE,
        "TDCritic {channel} at objective {objective}: expected {expected}, got {actual}",
    );
}
