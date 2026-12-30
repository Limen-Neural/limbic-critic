// SPDX-License-Identifier: MIT OR Apache-2.0

use limbic_critic::{CriticField, Environment, NonFiniteKind, SimpleCritic, TDCritic};

struct Observation(f32);

impl Environment for Observation {
    fn objective(&self) -> f32 {
        self.0
    }
}

fn main() {
    let valid = Observation(0.5);
    let invalid = Observation(f32::NAN);

    let simple = SimpleCritic::try_assess(&valid).expect("finite observation");
    assert_eq!(simple.dopamine, 0.5);
    let error = SimpleCritic::try_assess(&invalid).unwrap_err();
    assert_eq!(error.field(), CriticField::Objective);
    assert_eq!(error.kind(), NonFiniteKind::Nan);

    let mut td = TDCritic::new(0.5).expect("valid alpha");
    let mods = td.try_assess(&valid).expect("finite observation");
    assert!((mods.acetylcholine - 0.5_f32.tanh()).abs() < 1e-6);
    let error = td.try_assess(&invalid).unwrap_err();
    assert_eq!(error.field(), CriticField::Objective);
    assert_eq!(error.kind(), NonFiniteKind::Nan);
}
