//! How a guide's evaluation of a position scales the starting numbers of
//! its children, as EF-PN does (Winands and Schadd): the common search asks
//! the game's aid for the position's step (`chess::Aid::step`) and scales by
//! it here, for every game alike. Atomic's model predicts the chance of a
//! proof. Its dense layers and chess's model also foretell the proof number,
//! which corrects the one that the search starts with.

use super::Child;
use crate::model::correction;

/// EF-PN's parameters: how much a parent's evaluation weighs on its new
/// children's starting numbers.
const EF_A: u32 = 10;
const EF_B: u32 = 5;
/// How steeply a model's chance scales the starting numbers: by 10^MAGNITUDE
/// for each unit of its logit, down for proof numbers and up for disproof
/// numbers.
const MAGNITUDE: f32 = 0.25;
/// Under Atomic's model, proof numbers are counted in units this much finer, and
/// nothing else about them changes. A number is never less than 1. In whole
/// units all positions that the model is sure enough to win, up to 38% of the
/// attacker's, started at that least number, and the search could not tell a
/// good position from a much better one.
pub(super) const FINER: f32 = 16.0;

/// `x.round()`. WebAssembly has no instruction for it and calls a library
/// function, slowly; there, `round_by_truncation`.
#[cfg(target_arch = "wasm32")]
fn round(x: f32) -> f32 {
    round_by_truncation(x)
}

#[cfg(not(target_arch = "wasm32"))]
fn round(x: f32) -> f32 {
    x.round()
}

/// `x.round()` from instructions WebAssembly has: the difference from the
/// truncation is exact, and so is a step of one from it.
#[cfg(any(target_arch = "wasm32", test))]
pub(super) fn round_by_truncation(x: f32) -> f32 {
    let whole = x.trunc();
    if (x - whole).abs() >= 0.5 {
        whole + 1f32.copysign(x)
    } else {
        whole
    }
}

/// 10 to the `x`. Natively, `10f32.powf(x)` becomes the system's exp10f;
/// WebAssembly has none and calls a slow powf: there, 2 to the x log2(10) in
/// double precision, rounded once.
#[cfg(target_arch = "wasm32")]
fn exp10(x: f32) -> f32 {
    (f64::from(x) * std::f64::consts::LOG2_10).exp2() as f32
}

#[cfg(not(target_arch = "wasm32"))]
fn exp10(x: f32) -> f32 {
    10f32.powf(x)
}

/// How much a gentle step weighs on both starting numbers.
const GENTLE: f32 = 2.5;

/// How a guide's evaluation of an expanded position scales its new children's
/// starting numbers: linearly across the `[0, 2]` EF-PN bands (`Band`), less
/// so and alike for both numbers (`Gentle`), via symmetric multipliers
/// (`Scale`), exponentially via odds (`Model`, with what it multiplies both
/// numbers by), or a gentle step with a correction to proof alone (`Proof`).
#[derive(Clone, Copy)]
pub enum GuideStep {
    Band(f32),
    Gentle(f32),
    Scale { proof: f32, disproof: f32 },
    Model { step: f32, factors: [f32; 2] },
    Proof { log: f32, share: f32, band: f32 },
}

impl GuideStep {
    /// What the guide thinks of the position, as a logit: 0 for an even one,
    /// more the better it is for the attacker.
    pub(super) fn logit(self) -> f32 {
        match self {
            GuideStep::Band(step)
            | GuideStep::Gentle(step)
            | GuideStep::Model { step, .. }
            | GuideStep::Proof { band: step, .. } => {
                let step = step.clamp(1e-3, 2.0 - 1e-3);
                (step / (2.0 - step)).ln()
            }
            GuideStep::Scale { proof, disproof } => 0.5 * (disproof / proof).ln(),
        }
    }
}

/// Per-ply stack of guide steps along the active search line, shared by aids
/// that inherit a parent's step across forced or noisy positions.
#[derive(Default)]
pub(crate) struct GuideSteps(Vec<Option<GuideStep>>);

impl GuideSteps {
    #[inline(always)]
    pub(crate) fn clear(&mut self) {
        self.0.clear();
    }

    #[inline(always)]
    pub(crate) fn enter(&mut self, level: usize) {
        if self.0.len() <= level {
            self.0.resize(level + 1, None);
        } else {
            self.0[level] = None;
        }
    }

    #[inline(always)]
    pub(crate) fn defer(&mut self, level: usize) {
        if level > 0 && self.0.len() > level {
            self.0[level] = self.0[level - 1];
        }
    }

    #[inline(always)]
    pub(crate) fn inherit(&mut self, level: usize) -> Option<GuideStep> {
        let step = level
            .checked_sub(1)
            .and_then(|parent| self.0.get(parent).copied().flatten())?;
        if self.0.len() > level {
            self.0[level] = Some(step);
        }
        Some(step)
    }

    #[inline(always)]
    pub(crate) fn record(&mut self, level: usize, step: GuideStep) {
        if self.0.len() <= level {
            self.0.resize(level + 1, None);
        }
        self.0[level] = Some(step);
    }
}

/// Scales the new children's starting numbers by their parent's evaluation,
/// as EF-PN does (Winands and Schadd): `attacking` when the parent is the
/// attacker's, `step` from 0 (the defender clearly ahead) to 2. A model's step
/// scales both numbers through its odds: proof numbers grow by
/// 10^(-MAGNITUDE logit) and disproof numbers by 10^(MAGNITUDE logit) from
/// EF-PN's at an average position, proof numbers in `FINER` units.
pub(super) fn scale(children: &mut [Child], attacking: bool, step: Option<GuideStep>) {
    let Some(step) = step else {
        return;
    };
    let (a, b) = (EF_A as f32, EF_B as f32);
    // Never 0, which would settle a position.
    let times = |number: u32, factor: f32| (round(number as f32 * factor) as u32).clamp(1, 1 << 24);
    let both = |children: &mut [Child], proof: f32, disproof: f32| {
        for child in children.iter_mut().filter(|child| child.fresh) {
            let numbers = &mut child.value.numbers;
            numbers.proof = times(numbers.proof, proof);
            numbers.disproof = times(numbers.disproof, disproof);
        }
    };
    match step {
        GuideStep::Band(step) => {
            if attacking {
                let proof_factor = 1.0 + b * (2.0 - step);
                let disproof_factor = 1.0 + a * step;
                for child in children.iter_mut().filter(|child| child.fresh) {
                    let numbers = &mut child.value.numbers;
                    numbers.proof = times(numbers.proof, proof_factor);
                    numbers.disproof = times(numbers.disproof, disproof_factor);
                }
            } else {
                // A defence's new children start at proof number 1.
                let bonus = round(a * (2.0 - step)) as u32;
                let disproof_factor = 1.0 + b * step;
                for child in children.iter_mut().filter(|child| child.fresh) {
                    let numbers = &mut child.value.numbers;
                    numbers.proof = times(numbers.proof, 1.0) + bonus;
                    numbers.disproof = times(numbers.disproof, disproof_factor);
                }
            }
        }
        GuideStep::Gentle(step) => both(children, 1.0 + GENTLE * (2.0 - step), 1.0 + GENTLE * step),
        GuideStep::Scale { proof, disproof } => both(children, proof, disproof),
        GuideStep::Proof { log, share, band } => {
            let gentle = 1.0 + GENTLE * (2.0 - band);
            let today = today(children, attacking, gentle);
            // A share of the way to the foretold number itself.
            let correction = correction(today, log, [0.0, 1.0], share);
            both(children, gentle * correction, 1.0 + GENTLE * band);
        }
        GuideStep::Model { step, factors } => {
            let [proof, disproof] = factors;
            if attacking || (step > 0.0 && step < 2.0) {
                both(children, proof, disproof);
            } else {
                // A defence's new children start at proof number 1.
                let bonus = round(FINER * a * (2.0 - step)) as u32;
                for child in children.iter_mut().filter(|child| child.fresh) {
                    let numbers = &mut child.value.numbers;
                    numbers.proof = times(numbers.proof, FINER) + bonus;
                    numbers.disproof = times(numbers.disproof, disproof);
                }
            }
        }
    }
}

/// What a model's `step` at the attacker's position or the defender's
/// multiplies the new children's proof and disproof numbers by.
pub(super) fn model_factors(attacking: bool, step: f32) -> [f32; 2] {
    let (a, b) = (EF_A as f32, EF_B as f32);
    let (proof, disproof) = if attacking { (b, a) } else { (a, b) };
    if step > 0.0 && step < 2.0 {
        let logit = (step / (2.0 - step)).ln();
        [
            (FINER * (1.0 + proof) * exp10(-MAGNITUDE * logit)).max(1.0),
            ((1.0 + disproof) * exp10(MAGNITUDE * logit)).max(1.0),
        ]
    } else {
        [FINER * (1.0 + proof * (2.0 - step)), 1.0 + disproof * step]
    }
}

/// The position's proof number once its new children's are multiplied by
/// `factor`: the least new one for the attacker, as a known move has its own
/// number, and the sum over all replies for the defender. 0 without any.
pub(super) fn today(children: &[Child], attacking: bool, factor: f32) -> f32 {
    let numbers = |fresh: bool| {
        children
            .iter()
            .filter(move |child| child.fresh == fresh)
            .map(|child| child.value.numbers.proof)
    };
    if attacking {
        numbers(true).min().unwrap_or(0) as f32 * factor
    } else {
        let sum = |fresh: bool| numbers(fresh).map(u64::from).sum::<u64>() as f32;
        sum(true) * factor + sum(false)
    }
}

/// Deterministic perturbation in `[-1.0, 1.0)` from a position hash and seed.
#[inline(always)]
pub(crate) fn seed_unit(hash: u64, seed: u64) -> f32 {
    let mixed = (hash ^ seed).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (mixed >> 40) as f32 / (1 << 23) as f32 - 1.0
}

/// Perturbs a band step in `[0.0, 2.0]` by up to 1% of the range when `seed != 0`.
#[inline(always)]
pub(crate) fn perturb_band(hash: u64, seed: u64, step: f32) -> f32 {
    if seed == 0 {
        return step;
    }
    (step + 0.02 * seed_unit(hash, seed)).clamp(0.0, 2.0)
}

/// A model's step, between 0 and 2, with its odds, step / (2 - step), moved
/// by `unit` percent: computed in f64 and kept off the endpoints, which
/// `scale` treats apart.
pub(crate) fn perturb_model_step(step: f32, unit: f32) -> f32 {
    debug_assert!((0.0..=2.0).contains(&step));
    debug_assert!((-1.0..=1.0).contains(&unit));
    if step == 0.0 || step == 2.0 {
        return step;
    }
    let multiplier = 1.0 + 0.01 * f64::from(unit);
    let value = f64::from(step);
    let perturbed = (2.0 * value * multiplier / (2.0 - value + value * multiplier)) as f32;
    perturbed.clamp(f32::from_bits(1), f32::from_bits(2.0f32.to_bits() - 1))
}
