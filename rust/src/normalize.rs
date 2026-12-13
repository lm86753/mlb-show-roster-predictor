//! Port of `src.models.registry.normalize_attr_name` (and the SDS label /
//! alias tables it uses).
//!
//! The year-specific maps in the Python registry all resolve to the same
//! canonical values as `_CANONICAL`, so a single label table is equivalent
//! to `normalize_attr_name(name, game_year)` for every game year.

/// SDS API label → canonical attribute name (current / MLB 26 schema).
const CANONICAL: &[(&str, &str)] = &[
    ("CON L", "contact_left"),
    ("CON R", "contact_right"),
    ("POW L", "power_left"),
    ("POW R", "power_right"),
    ("VIS", "plate_vision"),
    ("DISC", "plate_discipline"),
    ("CLTCH", "batting_clutch"),
    ("BUNT", "bunting_ability"),
    ("DRAG", "drag_bunting_ability"),
    ("FLD", "fielding_ability"),
    ("ARM STR", "arm_strength"),
    ("ARM ACC", "arm_accuracy"),
    ("REACT", "reaction_time"),
    ("BLK", "blocking"),
    ("SPD", "speed"),
    ("BR AGG", "baserunning_aggression"),
    ("BR ABIL", "baserunning_ability"),
    ("H DUR", "hitting_durability"),
    ("F DUR", "fielding_durability"),
    ("VEL", "pitch_velocity"),
    ("CTRL", "pitch_control"),
    ("BRK", "pitch_movement"),
    ("STAM", "stamina"),
    ("P CLTCH", "pitching_clutch"),
    ("K/9", "k_per_9"),
    ("HR/9", "hr_per_9"),
    ("H/9 R", "h_per_9_r"),
    ("H/9", "h_per_9"),
    ("K/9 R", "k_per_9_r"),
    ("K/9 L", "k_per_9_l"),
    ("BB/9", "bb_per_9"),
];

/// Old / informal / abbreviated names → canonical names (keys are lowercase).
const ALIASES: &[(&str, &str)] = &[
    ("k/9_r", "k_per_9_r"),
    ("k/9_l", "k_per_9_l"),
    ("h/9_r", "h_per_9_r"),
    ("h/9", "h_per_9"),
    ("bb/9", "bb_per_9"),
    ("bb_per_bf", "k_per_9"),
    ("hr_per_bf", "hr_per_9"),
    ("clt", "batting_clutch"),
    ("vis", "plate_vision"),
    ("pclt", "pitching_clutch"),
    ("sta", "stamina"),
    ("acc", "arm_accuracy"),
    ("arm", "arm_strength"),
    ("reac", "fielding_ability"),
    ("reac_b", "fielding_ability"),
    ("reac_f", "fielding_ability"),
    ("reac_r", "fielding_ability"),
    ("steal", "speed"),
    ("bnt", "bunting_ability"),
    ("drg_bnt", "drag_bunting_ability"),
    ("pop", "blocking"),
    ("h/9 r", "h_per_9_r"),
    ("k/9 r", "k_per_9_r"),
    ("k/9 l", "k_per_9_l"),
    ("reac f", "fielding_ability"),
    ("reac b", "fielding_ability"),
    ("reac r", "fielding_ability"),
    ("reac l", "fielding_ability"),
    ("stl", "speed"),
    ("drg bnt", "drag_bunting_ability"),
];

/// Normalize any attribute name (SDS label, alias, or canonical) to its
/// canonical form. Mirrors the Python `normalize_attr_name` resolution order:
/// exact SDS label → lowercase alias → case-insensitive canonical → identity.
pub fn normalize_attr_name(name: &str) -> String {
    let name = name.trim();

    if let Some((_, canon)) = CANONICAL.iter().find(|(label, _)| *label == name) {
        return (*canon).to_string();
    }

    let lower = name.to_lowercase();
    if let Some((_, canon)) = ALIASES.iter().find(|(alias, _)| *alias == lower) {
        return (*canon).to_string();
    }

    if let Some((_, canon)) = CANONICAL.iter().find(|(_, canon)| canon.eq_ignore_ascii_case(&lower)) {
        return (*canon).to_string();
    }

    name.to_string()
}

#[cfg(test)]
mod tests {
    use super::normalize_attr_name as n;

    #[test]
    fn sds_labels() {
        assert_eq!(n("CTRL"), "pitch_control");
        assert_eq!(n("K/9 R"), "k_per_9_r");
        assert_eq!(n("BB/9"), "bb_per_9");
        assert_eq!(n("SPD"), "speed");
        assert_eq!(n("P CLTCH"), "pitching_clutch");
    }

    #[test]
    fn aliases() {
        assert_eq!(n("bb_per_bf"), "k_per_9"); // old buggy name for K/9
        assert_eq!(n("hr_per_bf"), "hr_per_9");
        assert_eq!(n("steal"), "speed");
        assert_eq!(n("stl"), "speed");
        assert_eq!(n("drg bnt"), "drag_bunting_ability");
        assert_eq!(n("reac l"), "fielding_ability");
        // Underscore "reac_l" is NOT an alias in the Python registry either —
        // it passes through unchanged (faithful port behavior).
        assert_eq!(n("reac_l"), "reac_l");
    }

    #[test]
    fn canonical_and_case() {
        assert_eq!(n("contact_left"), "contact_left");
        assert_eq!(n("CONTACT_LEFT"), "contact_left");
        assert_eq!(n("  SPD  "), "speed");
    }

    #[test]
    fn unknown_passes_through() {
        assert_eq!(n("totally_unknown"), "totally_unknown");
        assert_eq!(n(""), "");
    }
}