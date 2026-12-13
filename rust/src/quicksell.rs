//! Port of `src.config.quicksell_value` (Live Series quicksell values, MLB 26).

/// Quicksell value for a card OVR. `None` (missing OVR) maps to 0, matching
/// the Python callers' `current_ovr or 0`.
pub fn quicksell_value(ovr: Option<i64>) -> i64 {
    let ovr = ovr.unwrap_or(0);
    if ovr < 65 {
        5
    } else if ovr < 75 {
        25
    } else if ovr >= 92 {
        10_000
    } else {
        match ovr {
            75 => 50,
            76 => 75,
            77 => 100,
            78 => 125,
            79 => 150,
            80 => 400,
            81 => 600,
            82 => 900,
            83 => 1200,
            84 => 1500,
            85 => 3000,
            86 => 3750,
            87 => 4500,
            88 => 5500,
            89 => 7000,
            90 => 8000,
            91 => 9000,
            // Unreachable for 75..=91; stay defensive like the Python table.
            _ => 5,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::quicksell_value as q;

    #[test]
    fn tiers() {
        assert_eq!(q(Some(0)), 5);
        assert_eq!(q(Some(64)), 5);
        assert_eq!(q(Some(65)), 25);
        assert_eq!(q(Some(74)), 25);
        assert_eq!(q(Some(75)), 50);
        assert_eq!(q(Some(79)), 150);
        assert_eq!(q(Some(80)), 400);
        assert_eq!(q(Some(84)), 1500);
        assert_eq!(q(Some(85)), 3000);
        assert_eq!(q(Some(91)), 9000);
        assert_eq!(q(Some(92)), 10_000);
        assert_eq!(q(Some(99)), 10_000);
        assert_eq!(q(None), 5);
    }

    #[test]
    fn monotonic() {
        let vals: Vec<i64> = (40..100).map(|o| q(Some(o))).collect();
        assert!(vals.windows(2).all(|w| w[1] >= w[0]));
    }
}