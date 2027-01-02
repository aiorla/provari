//! A provability model: the chance that the attacker's win from a position
//! gets proven, from features the search has when it expands the position.
//! Logistic, with one set of weights for the attacker's positions and one for
//! the defender's. It may also read the network's first layer, as the
//! network's dense layers read it, and bring dense layers of its own. These
//! can also foretell the logarithm of the proof number (`Foretold`).
//! Chess's separate `ProofModel` uses just the dense layers, for that
//! number alone.

use std::fs;
use std::path::Path;

use serde_json::Value;

use crate::nnue::{Taught, Transformed};

/// The features, all from the attacker's side, roughly within -3..3.
pub const NAMES: [&str; FEATURES] = [
    "net",
    "net_ahead",
    "net_behind",
    "material",
    "pieces",
    "touching",
    "check",
    "moves",
    "forcing",
    "strong",
    "cheapest",
    "open",
    "good",
    "losing",
    "fifty",
];
pub const FEATURES: usize = 15;
/// The first of them, those that the network's value gives.
pub const NETWORK_FEATURES: usize = 3;
/// The network's first layer: the side to move's half, then the other's.
pub const LAYER: usize = 1024;

pub struct Model {
    attacker: Weights,
    defender: Weights,
    /// Whether the network grades the plain moves with this model: the
    /// file's `grade`, true unless it says false.
    grade: bool,
    /// Dense layers that give the network's value, its features `net`,
    /// `net_ahead` and `net_behind`, in place of the network's own.
    taught: Option<Taught>,
    /// What to make of their second output, if they have one.
    foretold: Option<Foretold>,
    /// The SHA-256 of the network that it was taught on, where the file says it.
    network: Option<String>,
}

struct Weights {
    bias: f32,
    weights: [f32; FEATURES],
    /// Weights on the network's first layer, each output taken over 127, if
    /// the model reads it.
    layer: Option<Box<[f32; LAYER]>>,
    /// The share proven among the positions it was fitted to.
    prior: f32,
}

impl Model {
    /// Reads a model file: `{"features": [...], "attacker": {"bias": b,
    /// "weights": [...], "layer": [...]}, "defender": {...}}`, with the
    /// features named and ordered as `NAMES`; `layer`, the weights on the
    /// network's first layer, is optional, and `"grade": false` leaves the
    /// plain moves ungraded by the network, as the model was fitted. So is
    /// `"layers": {"stacks": [...], "weights": "..."}`, dense layers of the
    /// model's own (`Taught`): for each raw stack the place of its layers, or
    /// null, and all layers in base64. They have a second output with
    /// `"proof": "..."` among them and `"foretold": {"means": [...], "lines":
    /// [...], "share": s}` beside them (`Foretold`). `"network_sha256"` names the
    /// network that the model belongs to (`belongs_to`).
    pub fn load(path: &Path) -> Result<Model, String> {
        let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Model::from_text(&text)
    }

    /// A model from its file's text.
    pub fn from_text(text: &str) -> Result<Model, String> {
        let model: Value = serde_json::from_str(text).map_err(|e| format!("model: {e}"))?;
        let names: Vec<&str> = model["features"]
            .as_array()
            .ok_or("model: no features")?
            .iter()
            .filter_map(Value::as_str)
            .collect();
        if names != NAMES {
            return Err("model: features differ from the prover's".into());
        }
        let weights = |side: &str| -> Result<Weights, String> {
            let side = &model[side];
            let values: Vec<f32> = side["weights"]
                .as_array()
                .ok_or("model: no weights")?
                .iter()
                .filter_map(Value::as_f64)
                .map(|value| value as f32)
                .collect();
            let layer = match side["layer"].as_array() {
                Some(layer) => {
                    let layer: Vec<f32> = layer
                        .iter()
                        .filter_map(Value::as_f64)
                        .map(|value| value as f32 / 127.0)
                        .collect();
                    let layer: Box<[f32; LAYER]> = layer
                        .into_boxed_slice()
                        .try_into()
                        .map_err(|_| "model: wrong number of layer weights")?;
                    Some(layer)
                }
                None => None,
            };
            Ok(Weights {
                layer,
                prior: side["prior"].as_f64().unwrap_or(0.5) as f32,
                bias: side["bias"].as_f64().ok_or("model: no bias")? as f32,
                weights: values
                    .try_into()
                    .map_err(|_| "model: wrong number of weights")?,
            })
        };
        let mut taught = if model["layers"].is_null() {
            None
        } else {
            Some(layers(&model["layers"], true)?)
        };
        let foretold = Foretold::of(&model["foretold"])?;
        if foretold.is_some() {
            let second = model["layers"]["proof"].as_str().and_then(from_base64);
            let (Some(layers), Some(second)) = (taught.take(), second) else {
                return Err("model: no layers that foretell the proof number".into());
            };
            taught = Some(layers.with_second(&second)?);
        }
        Ok(Model {
            attacker: weights("attacker")?,
            defender: weights("defender")?,
            grade: model["grade"].as_bool().unwrap_or(true),
            taught,
            foretold,
            network: model["network_sha256"].as_str().map(str::to_owned),
        })
    }

    /// Refuses a network, by its file's bytes, that isn't the one the model
    /// names as its own.
    pub fn belongs_to(&self, network: &[u8]) -> Result<(), String> {
        match &self.network {
            Some(own) if *own != fingerprint(network) => {
                Err("the model needs its matching --network".into())
            }
            _ => Ok(()),
        }
    }

    /// The dense layers that take the place of the network's own.
    pub fn taught(&self) -> Option<&Taught> {
        self.taught.as_ref()
    }

    /// What to make of these layers' second output, if they have one.
    pub fn foretold(&self) -> Option<&Foretold> {
        self.foretold.as_ref()
    }

    /// Whether the network grades the plain moves with this model.
    pub fn grades(&self) -> bool {
        self.grade
    }

    /// The share proven among the positions the model was fitted to.
    pub fn prior(&self, attacking: bool) -> f32 {
        if attacking {
            self.attacker.prior
        } else {
            self.defender.prior
        }
    }

    /// Whether the model reads the network's first layer, by itself or with
    /// its dense layers.
    pub fn reads_layer(&self) -> bool {
        self.attacker.layer.is_some() || self.defender.layer.is_some() || self.taught.is_some()
    }

    /// The contribution of the network's first layer for this side, or 0 if
    /// the model does not read the first layer.
    pub fn layer_score(&self, attacking: bool, layer: &Transformed) -> f32 {
        let weights = if attacking {
            &self.attacker
        } else {
            &self.defender
        };
        weights
            .layer
            .as_deref()
            .map_or(0.0, |weights| dot(weights, layer))
    }

    /// The chance that the position is proven, given a precomputed first-layer
    /// contribution (`layer_score`).
    pub fn predict_with_layer_score(
        &self,
        attacking: bool,
        features: &[f32; FEATURES],
        layer_score: f32,
    ) -> f32 {
        let weights = if attacking {
            &self.attacker
        } else {
            &self.defender
        };
        let sum = weights.bias
            + weights
                .weights
                .iter()
                .zip(features)
                .map(|(weight, feature)| weight * feature)
                .sum::<f32>()
            + layer_score;
        1.0 / (1.0 + (-sum).exp())
    }

    /// The chance that the position is proven, given the network's first
    /// layer when the model reads it.
    pub fn predict(
        &self,
        attacking: bool,
        features: &[f32; FEATURES],
        layer: Option<&Transformed>,
    ) -> f32 {
        let layer_score = layer.map_or(0.0, |layer| self.layer_score(attacking, layer));
        self.predict_with_layer_score(attacking, features, layer_score)
    }
}

/// What the second output of Atomic's dense layers says: the binary logarithm of
/// the proof number that a small search finds, and how much of it is news. Each
/// pair has the attacker's positions first, then the defender's.
pub struct Foretold {
    /// An output of 0: the mean over the positions taught.
    means: [f32; 2],
    /// `a` and `b`, by which today's number tells the same: `a + b log2(today)`.
    lines: [[f32; 2]; 2],
    /// The share of the rest by which the search corrects its number.
    share: f32,
}

impl Foretold {
    fn of(file: &Value) -> Result<Option<Foretold>, String> {
        if file.is_null() {
            return Ok(None);
        }
        let part = |name: &str| file[name].clone();
        let bad = |e| format!("model: foretold: {e}");
        let own = Foretold {
            means: serde_json::from_value(part("means")).map_err(bad)?,
            lines: serde_json::from_value(part("lines")).map_err(bad)?,
            share: serde_json::from_value(part("share")).map_err(bad)?,
        };
        let numbers = own.means.iter().chain(own.lines.as_flattened());
        if !numbers.copied().all(f32::is_finite) || !(0.0..=1.0).contains(&own.share) {
            return Err("model: foretold: a number out of range".into());
        }
        Ok(Some(own))
    }

    /// The logarithm, from what the layers give (`Taught::output_for`). As an
    /// evaluation, a high output is good for the side to move, so for the
    /// attacker it says a low number.
    #[inline(always)]
    pub fn log(&self, attacking: bool, output: i32) -> f32 {
        let output = f32::from(Taught::second_of(output)) / 1024.0;
        self.means[usize::from(!attacking)] + if attacking { -output } else { output }
    }

    /// What to multiply the proof numbers by where the search has `today` and
    /// the output says `log`.
    #[inline(always)]
    pub(crate) fn correction(&self, attacking: bool, today: f32, log: f32) -> f32 {
        correction(today, log, self.lines[usize::from(!attacking)], self.share)
    }
}

/// Two to the `share` of what a foretold logarithm says beyond the line
/// `a + b log2(today)`. Nothing where there is no number yet.
#[inline(always)]
pub(crate) fn correction(today: f32, log: f32, [a, b]: [f32; 2], share: f32) -> f32 {
    if share == 0.0 || today == 0.0 {
        return 1.0;
    }
    (share * (log - a - b * today.log2())).exp2()
}

/// The SHA-256 by which a model names its network.
pub fn fingerprint(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    use std::fmt::Write;
    let mut hash = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        write!(&mut hash, "{byte:02x}").unwrap();
    }
    hash
}

/// Chess's two sets of dense layers predict log2 of the attacker's proof
/// number. They need no features or fitted probabilities.
pub struct ProofModel {
    pub layers: Taught,
    /// Shares of the log prediction, with the attacker or defender to move.
    pub shares: [f32; 2],
    /// Also evaluate positions that normally inherit their parent's band.
    pub include_forced: bool,
}

impl ProofModel {
    /// A dense output of zero predicts 128. A positive value favours the
    /// side to move, so it lowers the prediction only on the attacker's turn.
    pub const CENTER: f32 = 7.0;

    pub fn log_proof(value: i32, attacking: bool) -> f32 {
        let output = value as f32 / 600.0;
        Self::CENTER + if attacking { -output } else { output }
    }

    /// Bind the dense layers to the exact first layer used in training.
    pub fn file(layers: Value, network: &[u8]) -> String {
        serde_json::json!({
            "target": "chess-log2-proof-v1",
            "network_sha256": fingerprint(network),
            "correction": {"attacker": 0.25, "defender": 0.25, "include_forced": false},
            "layers": layers,
        })
        .to_string()
    }

    /// Reads a model's file and refuses any `network`, by its file's bytes,
    /// but the one that it names. Without one the caller answers for the pair,
    /// as the browser build does, which has compared them.
    pub fn from_text(text: &str, network: Option<&[u8]>) -> Result<Self, String> {
        let file: Value = serde_json::from_str(text).map_err(|e| format!("model: {e}"))?;
        if file["target"] != "chess-log2-proof-v1" {
            return Err("expected a chess proof-number model".into());
        }
        if network.is_some_and(|network| file["network_sha256"] != fingerprint(network)) {
            return Err("the chess model needs its matching --network".into());
        }
        let (shares, include_forced) = Self::correction(&file["correction"])?;
        Ok(Self {
            layers: layers(&file["layers"], false)?,
            shares,
            include_forced,
        })
    }

    fn correction(options: &Value) -> Result<([f32; 2], bool), String> {
        let share = |side: &str| {
            options[side]
                .as_f64()
                .filter(|s| (0.0..=1.0).contains(s))
                .map(|s| s as f32)
                .ok_or_else(|| format!("model: {side} share must be in [0, 1]"))
        };
        let forced = options["include_forced"]
            .as_bool()
            .ok_or("model: expected include_forced")?;
        Ok(([share("attacker")?, share("defender")?], forced))
    }
}

/// Atomic may fall back to the playing network on a rare stack. A playing
/// evaluation cannot stand in for a proof number.
fn layers(layers: &Value, fallback: bool) -> Result<Taught, String> {
    let (Some(places), Some(weights)) = (layers["stacks"].as_array(), layers["weights"].as_str())
    else {
        return Err("model: layers without their stacks or weights".into());
    };
    let place = |place: &Value| {
        if fallback && place.is_null() {
            return Ok(None);
        }
        place
            .as_u64()
            .and_then(|p| u16::try_from(p).ok())
            .map(Some)
            .ok_or("model: invalid stack")
    };
    let places = places.iter().map(place).collect::<Result<_, _>>()?;
    let bytes = from_base64(weights).ok_or("model: layers that are not base64")?;
    Taught::new(places, &bytes).map_err(|e| format!("model: {e}"))
}

/// The bytes that `text` encodes in base64, with or without its padding.
pub fn from_base64(text: &str) -> Option<Vec<u8>> {
    let digits = text.trim_end_matches('=').as_bytes();
    let mut bytes = Vec::with_capacity(digits.len() / 4 * 3 + 2);
    for group in digits.chunks(4) {
        let mut bits = 0;
        for &digit in group {
            let value = match digit {
                b'A'..=b'Z' => digit - b'A',
                b'a'..=b'z' => digit - b'a' + 26,
                b'0'..=b'9' => digit - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                _ => return None,
            };
            bits = bits << 6 | u32::from(value);
        }
        let whole = group.len() * 6 / 8;
        bits <<= 6 * (4 - group.len());
        bytes.extend_from_slice(&bits.to_be_bytes()[1..1 + whole]);
    }
    Some(bytes)
}

/// Bytes in base64, as a model's file holds its layers.
pub fn to_base64(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut text = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for group in bytes.chunks(3) {
        let mut all = [0; 4];
        all[1..=group.len()].copy_from_slice(group);
        let bits = u32::from_be_bytes(all);
        for digit in 0..4 {
            text.push(if digit <= group.len() {
                char::from(DIGITS[(bits >> (18 - 6 * digit) & 63) as usize])
            } else {
                '='
            });
        }
    }
    text
}

/// A dot product in eight lanes, which the compiler turns into vector
/// instructions where a single running sum would stay serial: input i goes to
/// lane i % 8, each lane adds its terms in order, then the lanes are added in
/// order. Only the layer's nonzero chunks of four are read, the even ones
/// into lanes 0-3 and the odd ones into lanes 4-7. A skipped chunk's terms are
/// zeros, and adding a zero leaves a lane as it is (a lane is never -0, as it
/// starts at +0 and a sum of nonzero terms that cancel is +0), so the result
/// is the one all 1024 terms give, to the bit.
fn dot(weights: &[f32; LAYER], layer: &Transformed) -> f32 {
    let terms = |chunk: u16| {
        let at = usize::from(chunk) * 4;
        let weights: &[f32; 4] = weights[at..at + 4].try_into().expect("four weights");
        let values: &[u8; 4] = layer.values[at..at + 4].try_into().expect("four values");
        std::array::from_fn::<f32, 4, _>(|lane| weights[lane] * f32::from(values[lane]))
    };
    let add = |lanes: &mut [f32; 4], chunk: u16| {
        for (lane, term) in lanes.iter_mut().zip(terms(chunk)) {
            *lane += term;
        }
    };
    let [even, odd] = layer.nonzero();
    let both = even.len().min(odd.len());
    let (mut low, mut high) = ([0.0f32; 4], [0.0f32; 4]);
    // The two halves' sums advance side by side, each in its own order.
    for (&a, &b) in even[..both].iter().zip(&odd[..both]) {
        add(&mut low, a);
        add(&mut high, b);
    }
    for &chunk in &even[both..] {
        add(&mut low, chunk);
    }
    for &chunk in &odd[both..] {
        add(&mut high, chunk);
    }
    let lanes = [
        low[0], low[1], low[2], low[3], high[0], high[1], high[2], high[3],
    ];
    lanes.iter().sum()
}

/// A model for Atomic on the test network, whose layers foretell the proof
/// number.
#[cfg(test)]
pub(crate) fn foretelling(share: f32) -> Value {
    let (stacks, weights, second) = crate::nnue::tests::taught_twice();
    let side = serde_json::json!({
        "weights": vec![0.1; FEATURES], "layer": vec![0.001; LAYER], "bias": 0.0,
    });
    serde_json::json!({
        "features": NAMES, "attacker": side, "defender": side, "grade": false,
        "layers": {
            "stacks": stacks, "weights": to_base64(&weights), "proof": to_base64(&second),
        },
        "foretold": {"means": [8.5, 12.5], "lines": [[1.0, 0.5], [2.0, 1.0]], "share": share},
        "network_sha256": fingerprint(b"first"),
    })
}

#[cfg(test)]
mod tests {
    use super::{LAYER, Model, dot, foretelling, from_base64, to_base64};
    use crate::nnue::tests::Random;

    #[test]
    fn foretold_numbers_correct_by_what_is_news() {
        let read = |file: &serde_json::Value| Model::from_text(&file.to_string());
        let model = read(&foretelling(0.25)).unwrap();
        assert!(model.belongs_to(b"first").is_ok() && model.belongs_to(b"other").is_err());
        let foretold = model.foretold().unwrap();
        // A second output of 1.5 over a first one of 7.
        let output = 1536 << 16 | 7;
        assert_eq!(model.taught().unwrap().value_of(output), 7);
        assert_eq!(foretold.log(true, output), 7.0);
        assert_eq!(foretold.log(false, output), 14.0);
        // The search's 16 tells 3 and 6. What is beyond them counts a quarter.
        assert_eq!(foretold.correction(true, 16.0, 7.0), 2.0);
        assert_eq!(foretold.correction(false, 16.0, 14.0), 4.0);
        assert_eq!(foretold.correction(false, 16.0, 2.0), 0.5);
        assert_eq!(foretold.correction(false, 0.0, 14.0), 1.0);

        let without = |part: &str, name: &str| {
            let mut file = foretelling(0.25);
            file[part].as_object_mut().unwrap().remove(name);
            read(&file)
        };
        for (part, name) in [
            ("layers", "proof"),
            ("foretold", "means"),
            ("foretold", "lines"),
            ("foretold", "share"),
        ] {
            assert!(without(part, name).is_err(), "{name}");
        }
        assert!(read(&foretelling(1.5)).is_err());
        let mut file = foretelling(0.25);
        file["layers"] = serde_json::Value::Null;
        assert!(read(&file).is_err());
    }

    #[test]
    fn proof_corrections_are_bounded_and_specific_to_each_role() {
        use super::ProofModel;
        use serde_json::json;

        let settings =
            |attacker| json!({"attacker": attacker, "defender": 0.0, "include_forced": false});
        assert_eq!(
            ProofModel::correction(&settings(0.25)).unwrap(),
            ([0.25, 0.0], false)
        );
        for share in [-0.01, 1.01] {
            assert!(ProofModel::correction(&settings(share)).is_err());
        }
        assert!(ProofModel::correction(&json!({})).is_err());
        assert!(ProofModel::correction(&json!(null)).is_err());
    }

    #[test]
    fn proof_layers_must_be_complete_and_match_the_network() {
        use super::ProofModel;
        let (mut stacks, weights) = crate::nnue::tests::taught();
        let file = |stacks: &[Option<u16>]| {
            let layers = serde_json::json!({"stacks": stacks, "weights": to_base64(&weights)});
            ProofModel::file(layers, b"first")
        };
        assert!(ProofModel::from_text(&file(&stacks), None).is_err());
        stacks.fill(Some(0));
        let good = file(&stacks);
        for network in [None, Some(&b"first"[..])] {
            let model = ProofModel::from_text(&good, network).unwrap();
            assert_eq!(model.shares, [0.25; 2]);
            assert!(!model.include_forced);
        }
        assert!(ProofModel::from_text(&good, Some(b"other")).is_err());
        assert!(ProofModel::from_text("{}", None).is_err());
        assert_eq!(ProofModel::log_proof(600, true), ProofModel::CENTER - 1.0);
        assert_eq!(ProofModel::log_proof(600, false), ProofModel::CENTER + 1.0);
    }

    /// RFC 4648's examples, every byte there and back, and what is none.
    #[test]
    fn reads_base64() {
        for (text, bytes) in [
            ("Zm9vYmFy", "foobar"),
            ("Zm9vYmE=", "fooba"),
            ("Zm9vYg==", "foob"),
        ] {
            assert_eq!(from_base64(text).as_deref(), Some(bytes.as_bytes()));
            assert_eq!(to_base64(bytes.as_bytes()), text);
        }
        let all: Vec<u8> = (0..=255).rev().collect();
        assert_eq!(from_base64(&to_base64(&all)), Some(all));
        assert_eq!(from_base64("Zm9v\nYmFy"), None);
    }

    /// The dot product over all 1024 terms.
    fn dense(weights: &[f32; LAYER], layer: &[u8; LAYER]) -> f32 {
        let mut lanes = [0.0f32; 8];
        let (weights, _) = weights.as_chunks::<8>();
        let (layer, _) = layer.as_chunks::<8>();
        for (weights, layer) in weights.iter().zip(layer) {
            for ((lane, weight), &value) in lanes.iter_mut().zip(weights).zip(layer) {
                *lane += weight * f32::from(value);
            }
        }
        lanes.iter().sum()
    }

    /// Skipping the zero chunks gives the same sum to the bit, whatever the
    /// weights' signs and the layer's sparsity.
    #[test]
    fn sparse_dot_is_exact() {
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        for trial in 0..3000 {
            let scale = [1e-3, 1.0, 1e3][trial % 3];
            let weights: Box<[f32; LAYER]> = (0..LAYER)
                .map(|_| ((random.next() % 2001) as f32 - 1000.0) / 127.0 * scale)
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            let layer = random.layer(trial as u64 % 101);
            let expected = dense(&weights, &layer.values);
            assert_eq!(
                dot(&weights, &layer).to_bits(),
                expected.to_bits(),
                "trial {trial}"
            );
        }
    }
}
