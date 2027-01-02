//! The networks and models that searches take where their
//! command line names none, one a line as `data/networks.txt` lists them:
//! what each is for (a game or its model), its file's name, its
//! SHA-256 and where to download it. `data/fetch.sh` fetches them all.

const LISTED: &str = include_str!("../data/networks.txt");

/// The name of the default file for `what` and where to download it, if it
/// has one.
pub fn listed(what: &str) -> Option<(&'static str, &'static str)> {
    LISTED
        .lines()
        .filter(|line| !line.starts_with('#'))
        .find_map(
            |line| match line.split_whitespace().collect::<Vec<_>>()[..] {
                [listed, name, _, url] if listed == what => Some((name, url)),
                _ => None,
            },
        )
}

#[cfg(test)]
mod tests {
    use super::listed;

    /// Every game guided by a network has one, named after its digest, from
    /// a networks release. Atomic and chess have models too.
    #[test]
    fn lists_each_games_network() {
        for what in [
            "atomic",
            "atomic-model",
            "chess",
            "chess-model",
            "3check",
            "crazyhouse",
            "antichess",
        ] {
            let (name, url) = listed(what).expect(what);
            assert!(
                url.ends_with(&format!("/releases/download/networks/{name}")),
                "{url}"
            );
        }
        assert_eq!(listed("chess960"), None);
    }
}
