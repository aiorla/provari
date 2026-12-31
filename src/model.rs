//! A provability model: the chance that the attacker's win from a position
//! gets proven, from features the search has when it expands the position.
//! Logistic, with one set of weights for the attacker's positions and one for
//! the defender's. It may also read the network's first layer, as the
//! network's dense layers read it, and bring dense layers of its own.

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
    /// null, and all layers in base64.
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
        let layers = &model["layers"];
        let taught = match (layers["stacks"].as_array(), layers["weights"].as_str()) {
            (Some(places), Some(weights)) => {
                let place = |place: &Value| Some(place.as_u64()? as u16);
                let bytes = from_base64(weights).ok_or("model: layers that are not base64")?;
                let taught = Taught::new(places.iter().map(place).collect(), &bytes);
                Some(taught.map_err(|e| format!("model: {e}"))?)
            }
            _ if layers.is_null() => None,
            _ => return Err("model: layers without their stacks or weights".into()),
        };
        Ok(Model {
            attacker: weights("attacker")?,
            defender: weights("defender")?,
            grade: model["grade"].as_bool().unwrap_or(true),
            taught,
        })
    }

    /// The dense layers that take the place of the network's own.
    pub fn taught(&self) -> Option<&Taught> {
        self.taught.as_ref()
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

#[cfg(test)]
mod tests {
    use super::{LAYER, dot, from_base64, to_base64};
    use crate::nnue::tests::Random;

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
