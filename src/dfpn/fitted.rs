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
        base: [6.10005, -4.37101, 0.0, 0.0, 1.47266, 0.0],
        signs: [
            [-0.375585, 0.0],   // proof
            [0.0996703, 0.0],   // disproof
            [-1.46176, 0.0],    // proof_growth
            [0.130214, 0.0],    // won
            [-0.0945285, 0.0],  // refuted
            [0.016542, 0.0],    // guide_attacking
            [0.316559, 0.0],    // guide_defending
            [-0.00595098, 0.0], // pieces
            [0.0, 0.0],         // most
        ],
    },
    refuted: Weights {
        base: [0.417875, -3.27, 0.0, 0.0, 1.19107, 0.0],
        signs: [
            [0.127336, 0.0],   // proof
            [-0.235856, 0.0],  // disproof
            [0.908459, 0.0],   // proof_growth
            [0.0126764, 0.0],  // won
            [0.0831133, 0.0],  // refuted
            [0.43798, 0.0],    // guide_attacking
            [-0.918907, 0.0],  // guide_defending
            [-0.0512149, 0.0], // pieces
            [0.0, 0.0],        // most
        ],
    },
};

/// Antichess with a limit on the moves.
const ANTICHESS_LIMITED: Model = Model {
    ordinary: Weights {
        base: [-6.7595, 0.0, 0.0, 0.0, -0.0655423, 0.0],
        signs: [
            [0.400583, 0.0],   // proof
            [-0.130181, 0.0],  // disproof
            [2.38133, 0.0],    // proof_growth
            [-0.261415, 0.0],  // won
            [0.282138, 0.0],   // refuted
            [2.7879, 0.0],     // guide_attacking
            [-0.54667, 0.0],   // guide_defending
            [0.154784, 0.0],   // pieces
            [-0.0734426, 0.0], // most
        ],
    },
    known: Weights {
        base: [-6.57043, 7.59052, 0.765386, -0.0213556, 1.22102, -0.171655],
        signs: [
            [0.113236, -0.0273473], // proof
            [0.0254085, -0.103772], // disproof
            [0.428572, -1.0925],    // proof_growth
            [-0.0584678, 0.252801], // won
            [0.0944636, -0.283177], // refuted
            [0.523501, 0.566609],   // guide_attacking
            [-0.550487, 0.1245],    // guide_defending
            [0.015974, -0.0385406], // pieces
            [0.121195, -0.302974],  // most
        ],
    },
    won: Weights {
        base: [-3.69473, 0.388541, 0.0, 0.0, -1.1196, 0.0],
        signs: [
            [-0.166763, 0.0],  // proof
            [0.0561613, 0.0],  // disproof
            [-0.772496, 0.0],  // proof_growth
            [0.17209, 0.0],    // won
            [-0.137597, 0.0],  // refuted
            [0.40168, 0.0],    // guide_attacking
            [0.28486, 0.0],    // guide_defending
            [-0.0318835, 0.0], // pieces
            [0.0566041, 0.0],  // most
        ],
    },
    refuted: Weights {
        base: [9.27257, -4.77899, 0.0, 0.0, 1.95326, 0.0],
        signs: [
            [0.164638, 0.0],   // proof
            [-0.187318, 0.0],  // disproof
            [0.74523, 0.0],    // proof_growth
            [0.0292534, 0.0],  // won
            [0.475644, 0.0],   // refuted
            [0.236249, 0.0],   // guide_attacking
            [0.345266, 0.0],   // guide_defending
            [-0.0773322, 0.0], // pieces
            [-0.140621, 0.0],  // most
        ],
    },
};

/// Atomic.
const ATOMIC: Model = Model {
    ordinary: Weights {
        base: [-6.29167, 0.0, 0.0, 0.0, -0.24821, 0.0],
        signs: [
            [0.191875, 0.0],   // proof
            [0.0111056, 0.0],  // disproof
            [-0.646601, 0.0],  // proof_growth
            [0.134973, 0.0],   // won
            [-0.0439616, 0.0], // refuted
            [-0.678149, 0.0],  // guide_attacking
            [-0.139332, 0.0],  // guide_defending
            [0.101613, 0.0],   // pieces
            [0.0, 0.0],        // most
        ],
    },
    known: Weights {
        base: [2.14512, -5.63317, 0.586951, -0.143899, 1.51306, -0.66003],
        signs: [
            [-0.101705, -0.063923],   // proof
            [0.0663443, 0.198485],    // disproof
            [-0.444068, -0.230102],   // proof_growth
            [-0.125871, 0.184695],    // won
            [-0.0645576, 0.138833],   // refuted
            [0.722047, 0.0281395],    // guide_attacking
            [0.459664, 0.121955],     // guide_defending
            [-0.0725662, 0.00294377], // pieces
            [0.0, 0.0],               // most
        ],
    },
    won: Weights {
        base: [7.82838, -7.50783, 0.0, 0.0, 2.06543, 0.0],
        signs: [
            [-0.305892, 0.0],  // proof
            [0.152886, 0.0],   // disproof
            [-1.33072, 0.0],   // proof_growth
            [0.216869, 0.0],   // won
            [0.0258998, 0.0],  // refuted
            [0.427554, 0.0],   // guide_attacking
            [0.481737, 0.0],   // guide_defending
            [0.00973911, 0.0], // pieces
            [0.0, 0.0],        // most
        ],
    },
    refuted: Weights {
        base: [-5.25196, -1.31112, 0.0, 0.0, 0.0747622, 0.0],
        signs: [
            [0.147134, 0.0],   // proof
            [-0.0640042, 0.0], // disproof
            [1.90041, 0.0],    // proof_growth
            [-0.0545365, 0.0], // won
            [0.329946, 0.0],   // refuted
            [0.0158796, 0.0],  // guide_attacking
            [0.0653798, 0.0],  // guide_defending
            [-0.0950123, 0.0], // pieces
            [0.0, 0.0],        // most
        ],
    },
};

/// Standard chess.
const CHESS: Model = Model {
    ordinary: Weights {
        base: [-14.9982, 0.0, 0.0, 0.0, -1.88108, 0.0],
        signs: [
            [0.844402, 0.0],   // proof
            [-0.171058, 0.0],  // disproof
            [-0.983737, 0.0],  // proof_growth
            [-0.400574, 0.0],  // won
            [-0.0583209, 0.0], // refuted
            [-0.0873584, 0.0], // guide_attacking
            [0.119834, 0.0],   // guide_defending
            [0.184335, 0.0],   // pieces
            [0.0, 0.0],        // most
        ],
    },
    known: Weights {
        base: [1.06126, 1.22541, 0.719305, -0.324016, 1.10299, -0.333734],
        signs: [
            [-0.231981, -0.133532],   // proof
            [0.0912149, -0.0212025],  // disproof
            [-0.84958, 0.13084],      // proof_growth
            [-0.0566275, 0.231442],   // won
            [0.0429377, -0.132822],   // refuted
            [0.119131, 0.087232],     // guide_attacking
            [-0.176578, -0.121903],   // guide_defending
            [-0.0178536, -0.0125845], // pieces
            [0.0, 0.0],               // most
        ],
    },
    won: Weights {
        base: [4.37096, -2.02159, 0.0, 0.0, 0.849087, 0.0],
        signs: [
            [-0.338513, 0.0],  // proof
            [0.0452104, 0.0],  // disproof
            [-2.27496, 0.0],   // proof_growth
            [0.321107, 0.0],   // won
            [-0.116806, 0.0],  // refuted
            [0.0143963, 0.0],  // guide_attacking
            [-0.0872035, 0.0], // guide_defending
            [-0.0766412, 0.0], // pieces
            [0.0, 0.0],        // most
        ],
    },
    refuted: Weights {
        base: [-1.72396, -0.236988, 0.0, 0.0, -1.17695, 0.0],
        signs: [
            [0.118887, 0.0],     // proof
            [-0.144925, 0.0],    // disproof
            [1.70502, 0.0],      // proof_growth
            [-0.0241725, 0.0],   // won
            [0.470469, 0.0],     // refuted
            [-0.000175228, 0.0], // guide_attacking
            [-0.076666, 0.0],    // guide_defending
            [-0.0379441, 0.0],   // pieces
            [0.0, 0.0],          // most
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
