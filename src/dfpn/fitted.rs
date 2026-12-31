//! Each game's model of how its searches end (`estimate::Model`), fitted on
//! searches that ran on for long. A script writes this file: calibrate again
//! rather than change it here.

use super::estimate::{Model, Weights};

/// A game's model, if it has one, of searches with a limit on the moves
/// (`--most`) or without.
pub(super) fn model(game: &str, limited: bool) -> Option<&'static Model> {
    match (game, limited) {
        ("antichess", false) => Some(&ANTICHESS),
        ("antichess", true) => Some(&ANTICHESS_LIMITED),
        ("atomic", false) => Some(&ATOMIC),
        ("chess", false) => Some(&CHESS),
        ("chess", true) => Some(&CHESS_LIMITED),
        _ => None,
    }
}

/// Antichess.
const ANTICHESS: Model = Model {
    ordinary: Weights {
        base: [20.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        signs: [
            [0.0, 0.0], // proof
            [0.0, 0.0], // disproof
            [0.0, 0.0], // proof_growth
            [0.0, 0.0], // won
            [0.0, 0.0], // refuted
            [0.0, 0.0], // guide_attacking
            [0.0, 0.0], // guide_defending
            [0.0, 0.0], // pieces
            [0.0, 0.0], // most
        ],
    },
    known: Weights {
        base: [-20.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        signs: [
            [0.0, 0.0], // proof
            [0.0, 0.0], // disproof
            [0.0, 0.0], // proof_growth
            [0.0, 0.0], // won
            [0.0, 0.0], // refuted
            [0.0, 0.0], // guide_attacking
            [0.0, 0.0], // guide_defending
            [0.0, 0.0], // pieces
            [0.0, 0.0], // most
        ],
    },
    won: Weights {
        base: [-1.76236, -2.75322, 0.0, 0.0, 0.131699, 0.0],
        signs: [
            [-0.151753, 0.0],  // proof
            [0.163998, 0.0],   // disproof
            [-1.8582, 0.0],    // proof_growth
            [0.0929265, 0.0],  // won
            [-0.154507, 0.0],  // refuted
            [0.161126, 0.0],   // guide_attacking
            [0.952784, 0.0],   // guide_defending
            [-0.0243253, 0.0], // pieces
            [0.0, 0.0],        // most
        ],
    },
    refuted: Weights {
        base: [0.521449, -5.51528, 0.0, 0.0, 1.39523, 0.0],
        signs: [
            [0.247964, 0.0],   // proof
            [-0.248636, 0.0],  // disproof
            [0.661564, 0.0],   // proof_growth
            [-0.109744, 0.0],  // won
            [0.298093, 0.0],   // refuted
            [0.865669, 0.0],   // guide_attacking
            [-1.2288, 0.0],    // guide_defending
            [-0.0842228, 0.0], // pieces
            [0.0, 0.0],        // most
        ],
    },
};

/// Antichess with a limit on the moves.
const ANTICHESS_LIMITED: Model = Model {
    ordinary: Weights {
        base: [-7.40617, 0.0, 0.0, 0.0, 0.00122724, 0.0],
        signs: [
            [0.343001, 0.0],   // proof
            [-0.109377, 0.0],  // disproof
            [2.0205, 0.0],     // proof_growth
            [-0.243747, 0.0],  // won
            [0.188352, 0.0],   // refuted
            [2.25682, 0.0],    // guide_attacking
            [-0.363492, 0.0],  // guide_defending
            [0.197589, 0.0],   // pieces
            [-0.0744854, 0.0], // most
        ],
    },
    known: Weights {
        base: [-3.43581, 0.148417, 1.68175, -0.0525817, 2.04395, -0.184818],
        signs: [
            [0.133338, 0.000797054],  // proof
            [-0.0580808, 0.0464467],  // disproof
            [0.579719, -0.969824],    // proof_growth
            [-0.0307235, 0.133323],   // won
            [-0.0253491, -0.0145896], // refuted
            [-0.45621, -0.0806985],   // guide_attacking
            [0.737488, 0.803156],     // guide_defending
            [0.071709, 0.0284999],    // pieces
            [-0.0709618, -0.0767021], // most
        ],
    },
    won: Weights {
        base: [-4.58717, 0.847121, 0.0, 0.0, -1.36916, 0.0],
        signs: [
            [-0.162237, 0.0],  // proof
            [0.0395839, 0.0],  // disproof
            [-0.507421, 0.0],  // proof_growth
            [0.146093, 0.0],   // won
            [-0.189391, 0.0],  // refuted
            [0.710073, 0.0],   // guide_attacking
            [0.541339, 0.0],   // guide_defending
            [-0.0265266, 0.0], // pieces
            [0.0356395, 0.0],  // most
        ],
    },
    refuted: Weights {
        base: [7.47165, -4.56739, 0.0, 0.0, 1.82099, 0.0],
        signs: [
            [0.163923, 0.0],   // proof
            [-0.150445, 0.0],  // disproof
            [0.587487, 0.0],   // proof_growth
            [-0.0223001, 0.0], // won
            [0.416654, 0.0],   // refuted
            [0.321768, 0.0],   // guide_attacking
            [0.138469, 0.0],   // guide_defending
            [-0.0743514, 0.0], // pieces
            [-0.140047, 0.0],  // most
        ],
    },
};

/// Atomic.
const ATOMIC: Model = Model {
    ordinary: Weights {
        base: [-7.7121, 0.0, 0.0, 0.0, -0.426145, 0.0],
        signs: [
            [0.160932, 0.0],   // proof
            [-0.0585935, 0.0], // disproof
            [0.604306, 0.0],   // proof_growth
            [0.16127, 0.0],    // won
            [-0.0920885, 0.0], // refuted
            [-0.93768, 0.0],   // guide_attacking
            [0.442449, 0.0],   // guide_defending
            [0.214582, 0.0],   // pieces
            [0.0, 0.0],        // most
        ],
    },
    known: Weights {
        base: [2.50043, -4.58757, 0.555864, 0.175706, 1.88454, -0.184893],
        signs: [
            [-0.016331, -0.208422], // proof
            [-0.0550478, 0.190441], // disproof
            [-0.583438, 0.264804],  // proof_growth
            [-0.120717, 0.189151],  // won
            [-0.192324, 0.0248816], // refuted
            [0.500359, 0.145128],   // guide_attacking
            [0.423122, -0.108749],  // guide_defending
            [-0.142425, 0.0300581], // pieces
            [0.0, 0.0],             // most
        ],
    },
    won: Weights {
        base: [17.2396, -8.02685, 0.0, 0.0, 2.24943, 0.0],
        signs: [
            [-0.337882, 0.0],  // proof
            [-0.135776, 0.0],  // disproof
            [-1.46436, 0.0],   // proof_growth
            [0.398023, 0.0],   // won
            [-0.0890373, 0.0], // refuted
            [0.469854, 0.0],   // guide_attacking
            [0.354999, 0.0],   // guide_defending
            [-0.159885, 0.0],  // pieces
            [0.0, 0.0],        // most
        ],
    },
    refuted: Weights {
        base: [-7.79713, 0.737639, 0.0, 0.0, -1.15873, 0.0],
        signs: [
            [0.209403, 0.0],   // proof
            [-0.0780428, 0.0], // disproof
            [1.38612, 0.0],    // proof_growth
            [-0.0590721, 0.0], // won
            [0.31509, 0.0],    // refuted
            [0.0480084, 0.0],  // guide_attacking
            [-0.0154904, 0.0], // guide_defending
            [-0.11177, 0.0],   // pieces
            [0.0, 0.0],        // most
        ],
    },
};

/// Standard chess.
const CHESS: Model = Model {
    ordinary: Weights {
        base: [-9.95876, 0.0, 0.0, 0.0, -0.393369, 0.0],
        signs: [
            [0.885656, 0.0],   // proof
            [-0.265002, 0.0],  // disproof
            [-1.44977, 0.0],   // proof_growth
            [-0.406762, 0.0],  // won
            [0.0589489, 0.0],  // refuted
            [-0.0658253, 0.0], // guide_attacking
            [0.0575986, 0.0],  // guide_defending
            [0.176223, 0.0],   // pieces
            [0.0, 0.0],        // most
        ],
    },
    known: Weights {
        base: [2.13625, 0.428265, 0.122813, -0.297209, 0.614648, -0.586593],
        signs: [
            [-0.243541, -0.0979881],   // proof
            [0.0925665, -0.0394043],   // disproof
            [-0.758988, 0.132472],     // proof_growth
            [-0.0845923, 0.303424],    // won
            [0.176936, -0.262724],     // refuted
            [0.231605, -0.0335013],    // guide_attacking
            [-0.154754, -0.220181],    // guide_defending
            [-0.0105032, 0.000526998], // pieces
            [0.0, 0.0],                // most
        ],
    },
    won: Weights {
        base: [9.91151, -6.15124, 0.0, 0.0, 1.65803, 0.0],
        signs: [
            [-0.396504, 0.0],   // proof
            [0.000446086, 0.0], // disproof
            [-3.3452, 0.0],     // proof_growth
            [0.363584, 0.0],    // won
            [-0.14543, 0.0],    // refuted
            [0.0570114, 0.0],   // guide_attacking
            [0.00574068, 0.0],  // guide_defending
            [-0.101417, 0.0],   // pieces
            [0.0, 0.0],         // most
        ],
    },
    refuted: Weights {
        base: [0.902251, -3.4523, 0.0, 0.0, 1.72572, 0.0],
        signs: [
            [0.106263, 0.0],   // proof
            [-0.11425, 0.0],   // disproof
            [3.68573, 0.0],    // proof_growth
            [-0.0760129, 0.0], // won
            [0.436679, 0.0],   // refuted
            [0.121988, 0.0],   // guide_attacking
            [-0.152724, 0.0],  // guide_defending
            [-0.138968, 0.0],  // pieces
            [0.0, 0.0],        // most
        ],
    },
};

/// Standard chess with a limit on the moves.
const CHESS_LIMITED: Model = Model {
    ordinary: Weights {
        base: [-10.9598, 0.0, 0.0, 0.0, -0.853579, 0.0],
        signs: [
            [0.654456, 0.0],   // proof
            [-0.217985, 0.0],  // disproof
            [-0.304817, 0.0],  // proof_growth
            [-0.339775, 0.0],  // won
            [-0.197539, 0.0],  // refuted
            [0.16021, 0.0],    // guide_attacking
            [-0.0407659, 0.0], // guide_defending
            [0.16031, 0.0],    // pieces
            [-0.0927163, 0.0], // most
        ],
    },
    known: Weights {
        base: [0.448687, 0.839401, 0.31301, 0.0198583, 0.374417, 0.00833265],
        signs: [
            [-0.0119463, -0.0648115], // proof
            [0.00952323, 0.00889836], // disproof
            [-0.276941, 0.122673],    // proof_growth
            [0.0916165, 0.12282],     // won
            [0.0871791, 0.0142925],   // refuted
            [0.0495296, 0.0522063],   // guide_attacking
            [-0.139925, -0.0887436],  // guide_defending
            [0.0066066, 0.0104469],   // pieces
            [-0.0139733, -0.0123721], // most
        ],
    },
    won: Weights {
        base: [-2.25003, -1.9864, 0.0, 0.0, -0.0260042, 0.0],
        signs: [
            [-0.0829252, 0.0], // proof
            [0.0279779, 0.0],  // disproof
            [-0.368254, 0.0],  // proof_growth
            [0.0862585, 0.0],  // won
            [0.040617, 0.0],   // refuted
            [0.0958823, 0.0],  // guide_attacking
            [0.0492907, 0.0],  // guide_defending
            [-0.0208302, 0.0], // pieces
            [0.00110175, 0.0], // most
        ],
    },
    refuted: Weights {
        base: [1.55915, -2.51511, 0.0, 0.0, 0.190077, 0.0],
        signs: [
            [-0.00207497, 0.0], // proof
            [-0.068552, 0.0],   // disproof
            [0.429538, 0.0],    // proof_growth
            [-0.0291114, 0.0],  // won
            [0.599685, 0.0],    // refuted
            [0.0448455, 0.0],   // guide_attacking
            [-0.0499625, 0.0],  // guide_defending
            [0.0822074, 0.0],   // pieces
            [-0.016341, 0.0],   // most
        ],
    },
};
