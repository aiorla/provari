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
            [0.0, 0.0, 0.0], // proof
            [0.0, 0.0, 0.0], // disproof
            [0.0, 0.0, 0.0], // proof_growth
            [0.0, 0.0, 0.0], // won
            [0.0, 0.0, 0.0], // refuted
            [0.0, 0.0, 0.0], // guide_attacking
            [0.0, 0.0, 0.0], // guide_defending
            [0.0, 0.0, 0.0], // pieces
            [0.0, 0.0, 0.0], // most
            [0.0, 0.0, 0.0], // home
            [0.0, 0.0, 0.0], // value
            [0.0, 0.0, 0.0], // hoped
        ],
    },
    known: Weights {
        base: [-20.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        signs: [
            [0.0, 0.0, 0.0], // proof
            [0.0, 0.0, 0.0], // disproof
            [0.0, 0.0, 0.0], // proof_growth
            [0.0, 0.0, 0.0], // won
            [0.0, 0.0, 0.0], // refuted
            [0.0, 0.0, 0.0], // guide_attacking
            [0.0, 0.0, 0.0], // guide_defending
            [0.0, 0.0, 0.0], // pieces
            [0.0, 0.0, 0.0], // most
            [0.0, 0.0, 0.0], // home
            [0.0, 0.0, 0.0], // value
            [0.0, 0.0, 0.0], // hoped
        ],
    },
    won: Weights {
        base: [-1.76236, -2.75322, 0.0, 0.0, 0.131699, 0.0],
        signs: [
            [-0.151753, 0.0, 0.0],  // proof
            [0.163998, 0.0, 0.0],   // disproof
            [-1.8582, 0.0, 0.0],    // proof_growth
            [0.0929265, 0.0, 0.0],  // won
            [-0.154507, 0.0, 0.0],  // refuted
            [0.161126, 0.0, 0.0],   // guide_attacking
            [0.952784, 0.0, 0.0],   // guide_defending
            [-0.0243253, 0.0, 0.0], // pieces
            [0.0, 0.0, 0.0],        // most
            [0.0, 0.0, 0.0],        // home
            [0.0, 0.0, 0.0],        // value
            [0.0, 0.0, 0.0],        // hoped
        ],
    },
    refuted: Weights {
        base: [0.521449, -5.51528, 0.0, 0.0, 1.39523, 0.0],
        signs: [
            [0.247964, 0.0, 0.0],   // proof
            [-0.248636, 0.0, 0.0],  // disproof
            [0.661564, 0.0, 0.0],   // proof_growth
            [-0.109744, 0.0, 0.0],  // won
            [0.298093, 0.0, 0.0],   // refuted
            [0.865669, 0.0, 0.0],   // guide_attacking
            [-1.2288, 0.0, 0.0],    // guide_defending
            [-0.0842228, 0.0, 0.0], // pieces
            [0.0, 0.0, 0.0],        // most
            [0.0, 0.0, 0.0],        // home
            [0.0, 0.0, 0.0],        // value
            [0.0, 0.0, 0.0],        // hoped
        ],
    },
};

/// Antichess with a limit on the moves.
const ANTICHESS_LIMITED: Model = Model {
    ordinary: Weights {
        base: [-7.40617, 0.0, 0.0, 0.0, 0.00122724, 0.0],
        signs: [
            [0.343001, 0.0, 0.0],   // proof
            [-0.109377, 0.0, 0.0],  // disproof
            [2.0205, 0.0, 0.0],     // proof_growth
            [-0.243747, 0.0, 0.0],  // won
            [0.188352, 0.0, 0.0],   // refuted
            [2.25682, 0.0, 0.0],    // guide_attacking
            [-0.363492, 0.0, 0.0],  // guide_defending
            [0.197589, 0.0, 0.0],   // pieces
            [-0.0744854, 0.0, 0.0], // most
            [0.0, 0.0, 0.0],        // home
            [0.0, 0.0, 0.0],        // value
            [0.0, 0.0, 0.0],        // hoped
        ],
    },
    known: Weights {
        base: [-3.43581, 0.148417, 1.68175, -0.0525817, 2.04395, -0.184818],
        signs: [
            [0.133338, 0.000797054, 0.0],  // proof
            [-0.0580808, 0.0464467, 0.0],  // disproof
            [0.579719, -0.969824, 0.0],    // proof_growth
            [-0.0307235, 0.133323, 0.0],   // won
            [-0.0253491, -0.0145896, 0.0], // refuted
            [-0.45621, -0.0806985, 0.0],   // guide_attacking
            [0.737488, 0.803156, 0.0],     // guide_defending
            [0.071709, 0.0284999, 0.0],    // pieces
            [-0.0709618, -0.0767021, 0.0], // most
            [0.0, 0.0, 0.0],               // home
            [0.0, 0.0, 0.0],               // value
            [0.0, 0.0, 0.0],               // hoped
        ],
    },
    won: Weights {
        base: [-4.58717, 0.847121, 0.0, 0.0, -1.36916, 0.0],
        signs: [
            [-0.162237, 0.0, 0.0],  // proof
            [0.0395839, 0.0, 0.0],  // disproof
            [-0.507421, 0.0, 0.0],  // proof_growth
            [0.146093, 0.0, 0.0],   // won
            [-0.189391, 0.0, 0.0],  // refuted
            [0.710073, 0.0, 0.0],   // guide_attacking
            [0.541339, 0.0, 0.0],   // guide_defending
            [-0.0265266, 0.0, 0.0], // pieces
            [0.0356395, 0.0, 0.0],  // most
            [0.0, 0.0, 0.0],        // home
            [0.0, 0.0, 0.0],        // value
            [0.0, 0.0, 0.0],        // hoped
        ],
    },
    refuted: Weights {
        base: [7.47165, -4.56739, 0.0, 0.0, 1.82099, 0.0],
        signs: [
            [0.163923, 0.0, 0.0],   // proof
            [-0.150445, 0.0, 0.0],  // disproof
            [0.587487, 0.0, 0.0],   // proof_growth
            [-0.0223001, 0.0, 0.0], // won
            [0.416654, 0.0, 0.0],   // refuted
            [0.321768, 0.0, 0.0],   // guide_attacking
            [0.138469, 0.0, 0.0],   // guide_defending
            [-0.0743514, 0.0, 0.0], // pieces
            [-0.140047, 0.0, 0.0],  // most
            [0.0, 0.0, 0.0],        // home
            [0.0, 0.0, 0.0],        // value
            [0.0, 0.0, 0.0],        // hoped
        ],
    },
};

/// Atomic.
const ATOMIC: Model = Model {
    ordinary: Weights {
        base: [1.19274, 0.0, 0.0, 0.0, -0.26805, 0.0],
        signs: [
            [0.0713472, 0.0, 0.0],   // proof
            [-0.0253608, 0.0, 0.0],  // disproof
            [-0.0847196, 0.0, 0.0],  // proof_growth
            [0.0256223, 0.0, 0.0],   // won
            [0.00866121, 0.0, 0.0],  // refuted
            [-0.770794, 0.0, 0.0],   // guide_attacking
            [0.628697, 0.0, 0.0],    // guide_defending
            [-0.138604, 0.0, 0.0],   // pieces
            [0.0, 0.0, 0.0],         // most
            [0.200296, 0.0, 0.0],    // home
            [-0.00117761, 0.0, 0.0], // value
            [-0.430019, 0.0, 0.0],   // hoped
        ],
    },
    known: Weights {
        base: [-7.13135, 1.18434, 0.199704, 0.306582, 1.96659, -0.266451],
        signs: [
            [0.528011, -0.237955, -0.0227945],        // proof
            [-0.0524369, 0.113422, 0.00598691],       // disproof
            [0.662261, -0.222446, -0.0435874],        // proof_growth
            [-0.00152425, 0.204683, -0.00623957],     // won
            [-0.0980006, -0.0639808, -0.00343611],    // refuted
            [0.575079, 0.226309, -0.00820203],        // guide_attacking
            [-0.408598, 0.0742796, 0.0364154],        // guide_defending
            [-0.00551391, -0.13998, 0.00686922],      // pieces
            [0.0, 0.0, 0.0],                          // most
            [0.0883, -0.0325255, -0.00473816],        // home
            [0.000185213, -0.000361529, 2.85584e-05], // value
            [-1.88902, -0.141597, 0.0713696],         // hoped
        ],
    },
    won: Weights {
        base: [0.632631, -5.11911, 0.0, 0.0, 0.883089, 0.0],
        signs: [
            [0.00425057, 0.0, 0.0], // proof
            [0.0147195, 0.0, 0.0],  // disproof
            [-0.20418, 0.0, 0.0],   // proof_growth
            [0.178647, 0.0, 0.0],   // won
            [-0.172068, 0.0, 0.0],  // refuted
            [0.457696, 0.0, 0.0],   // guide_attacking
            [0.317297, 0.0, 0.0],   // guide_defending
            [-0.0528396, 0.0, 0.0], // pieces
            [0.0, 0.0, 0.0],        // most
            [-0.0432156, 0.0, 0.0], // home
            [0.00113313, 0.0, 0.0], // value
            [0.217609, 0.0, 0.0],   // hoped
        ],
    },
    refuted: Weights {
        base: [-4.78218, -1.13536, 0.0, 0.0, -0.238754, 0.0],
        signs: [
            [0.295213, 0.0, 0.0],     // proof
            [-0.112382, 0.0, 0.0],    // disproof
            [-0.152371, 0.0, 0.0],    // proof_growth
            [0.0558993, 0.0, 0.0],    // won
            [0.348582, 0.0, 0.0],     // refuted
            [0.041747, 0.0, 0.0],     // guide_attacking
            [-0.156308, 0.0, 0.0],    // guide_defending
            [-0.0596932, 0.0, 0.0],   // pieces
            [0.0, 0.0, 0.0],          // most
            [-0.0651272, 0.0, 0.0],   // home
            [-0.000995121, 0.0, 0.0], // value
            [-0.259335, 0.0, 0.0],    // hoped
        ],
    },
};

/// Standard chess.
const CHESS: Model = Model {
    ordinary: Weights {
        base: [-13.7159, 0.0, 0.0, 0.0, -0.520768, 0.0],
        signs: [
            [1.1395, 0.0, 0.0],     // proof
            [-0.231531, 0.0, 0.0],  // disproof
            [-1.85403, 0.0, 0.0],   // proof_growth
            [-0.260692, 0.0, 0.0],  // won
            [-0.0890038, 0.0, 0.0], // refuted
            [-0.16919, 0.0, 0.0],   // guide_attacking
            [0.0241696, 0.0, 0.0],  // guide_defending
            [0.185011, 0.0, 0.0],   // pieces
            [0.0, 0.0, 0.0],        // most
            [0.0, 0.0, 0.0],        // home
            [0.0, 0.0, 0.0],        // value
            [0.0, 0.0, 0.0],        // hoped
        ],
    },
    known: Weights {
        base: [
            0.706598, 1.29505, 0.0961854, -0.0636748, 0.452369, -0.223154,
        ],
        signs: [
            [-0.260378, -0.0351574, 0.0],     // proof
            [0.15435, -0.0751596, 0.0],       // disproof
            [-1.10486, 0.470423, 0.0],        // proof_growth
            [-0.110625, 0.294159, 0.0],       // won
            [0.161868, -0.166267, 0.0],       // refuted
            [0.0556886, 0.0231443, 0.0],      // guide_attacking
            [-0.166337, -0.0472398, 0.0],     // guide_defending
            [-0.00480527, -0.000300847, 0.0], // pieces
            [0.0, 0.0, 0.0],                  // most
            [0.0, 0.0, 0.0],                  // home
            [0.0, 0.0, 0.0],                  // value
            [0.0, 0.0, 0.0],                  // hoped
        ],
    },
    won: Weights {
        base: [6.073, -4.12971, 0.0, 0.0, 1.4344, 0.0],
        signs: [
            [-0.61493, 0.0, 0.0],  // proof
            [0.0947873, 0.0, 0.0], // disproof
            [-0.898642, 0.0, 0.0], // proof_growth
            [0.432471, 0.0, 0.0],  // won
            [-0.480603, 0.0, 0.0], // refuted
            [0.129246, 0.0, 0.0],  // guide_attacking
            [0.0414324, 0.0, 0.0], // guide_defending
            [-0.165875, 0.0, 0.0], // pieces
            [0.0, 0.0, 0.0],       // most
            [0.0, 0.0, 0.0],       // home
            [0.0, 0.0, 0.0],       // value
            [0.0, 0.0, 0.0],       // hoped
        ],
    },
    refuted: Weights {
        base: [1.69064, -3.46286, 0.0, 0.0, 1.18626, 0.0],
        signs: [
            [0.0236902, 0.0, 0.0], // proof
            [-0.141438, 0.0, 0.0], // disproof
            [2.87161, 0.0, 0.0],   // proof_growth
            [-0.160948, 0.0, 0.0], // won
            [0.527221, 0.0, 0.0],  // refuted
            [-0.171717, 0.0, 0.0], // guide_attacking
            [-0.342047, 0.0, 0.0], // guide_defending
            [-0.121422, 0.0, 0.0], // pieces
            [0.0, 0.0, 0.0],       // most
            [0.0, 0.0, 0.0],       // home
            [0.0, 0.0, 0.0],       // value
            [0.0, 0.0, 0.0],       // hoped
        ],
    },
};

/// Standard chess with a limit on the moves.
const CHESS_LIMITED: Model = Model {
    ordinary: Weights {
        base: [-10.9598, 0.0, 0.0, 0.0, -0.853579, 0.0],
        signs: [
            [0.654456, 0.0, 0.0],   // proof
            [-0.217985, 0.0, 0.0],  // disproof
            [-0.304817, 0.0, 0.0],  // proof_growth
            [-0.339775, 0.0, 0.0],  // won
            [-0.197539, 0.0, 0.0],  // refuted
            [0.16021, 0.0, 0.0],    // guide_attacking
            [-0.0407659, 0.0, 0.0], // guide_defending
            [0.16031, 0.0, 0.0],    // pieces
            [-0.0927163, 0.0, 0.0], // most
            [0.0, 0.0, 0.0],        // home
            [0.0, 0.0, 0.0],        // value
            [0.0, 0.0, 0.0],        // hoped
        ],
    },
    known: Weights {
        base: [0.448687, 0.839401, 0.31301, 0.0198583, 0.374417, 0.00833265],
        signs: [
            [-0.0119463, -0.0648115, 0.0], // proof
            [0.00952323, 0.00889836, 0.0], // disproof
            [-0.276941, 0.122673, 0.0],    // proof_growth
            [0.0916165, 0.12282, 0.0],     // won
            [0.0871791, 0.0142925, 0.0],   // refuted
            [0.0495296, 0.0522063, 0.0],   // guide_attacking
            [-0.139925, -0.0887436, 0.0],  // guide_defending
            [0.0066066, 0.0104469, 0.0],   // pieces
            [-0.0139733, -0.0123721, 0.0], // most
            [0.0, 0.0, 0.0],               // home
            [0.0, 0.0, 0.0],               // value
            [0.0, 0.0, 0.0],               // hoped
        ],
    },
    won: Weights {
        base: [-2.25003, -1.9864, 0.0, 0.0, -0.0260042, 0.0],
        signs: [
            [-0.0829252, 0.0, 0.0], // proof
            [0.0279779, 0.0, 0.0],  // disproof
            [-0.368254, 0.0, 0.0],  // proof_growth
            [0.0862585, 0.0, 0.0],  // won
            [0.040617, 0.0, 0.0],   // refuted
            [0.0958823, 0.0, 0.0],  // guide_attacking
            [0.0492907, 0.0, 0.0],  // guide_defending
            [-0.0208302, 0.0, 0.0], // pieces
            [0.00110175, 0.0, 0.0], // most
            [0.0, 0.0, 0.0],        // home
            [0.0, 0.0, 0.0],        // value
            [0.0, 0.0, 0.0],        // hoped
        ],
    },
    refuted: Weights {
        base: [1.55915, -2.51511, 0.0, 0.0, 0.190077, 0.0],
        signs: [
            [-0.00207497, 0.0, 0.0], // proof
            [-0.068552, 0.0, 0.0],   // disproof
            [0.429538, 0.0, 0.0],    // proof_growth
            [-0.0291114, 0.0, 0.0],  // won
            [0.599685, 0.0, 0.0],    // refuted
            [0.0448455, 0.0, 0.0],   // guide_attacking
            [-0.0499625, 0.0, 0.0],  // guide_defending
            [0.0822074, 0.0, 0.0],   // pieces
            [-0.016341, 0.0, 0.0],   // most
            [0.0, 0.0, 0.0],         // home
            [0.0, 0.0, 0.0],         // value
            [0.0, 0.0, 0.0],         // hoped
        ],
    },
};
