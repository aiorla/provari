// The public games in UCI order, with the default first. The native
// commands and the browser each expand this list in their own crate.
// An arrow names the browser's whole-network field. Atomic and Antichess
// load their guides separately.
public_games! {
    Atomic,
    Chess => chess,
    Chess960 => chess,
    ThreeCheck => three_check,
    Crazyhouse => crazyhouse,
    Antichess,
}
