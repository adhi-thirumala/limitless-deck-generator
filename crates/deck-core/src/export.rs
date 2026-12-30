//! PTCGL-style import text.

use std::fmt::Write;

pub struct DeckLine<'a> {
    pub qty: u32,
    pub name: &'a str,
    pub set: &'a str,
    pub number: &'a str,
    pub category: &'a str,
}

/// Limitless set code -> import set code, where they differ. Each mapping was
/// checked by round-tripping through the Limitless decklist parser.
pub fn import_set_code(set: &str) -> &str {
    match set {
        "SVP" => "PR-SV",
        "SP" => "PR-SW",
        "SMP" => "PR-SM",
        "XYP" => "PR-XY",
        "BWP" => "PR-BLW",
        "HSP" => "PR-HS",
        other => other,
    }
}

const SECTIONS: [(&str, &str); 3] = [("pokemon", "Pokémon"), ("trainer", "Trainer"), ("energy", "Energy")];

/// Sections in Pokémon / Trainer / Energy order; lines keep image order within a section.
#[optimize(size)]
pub fn ptcgl_text(lines: &[DeckLine]) -> String {
    let mut out = String::new();
    for (key, title) in SECTIONS {
        let section: Vec<&DeckLine> = lines.iter().filter(|l| l.category == key).collect();
        if section.is_empty() {
            continue;
        }
        let total: u32 = section.iter().map(|l| l.qty).sum();
        writeln!(out, "{title}: {total}").unwrap();
        for l in section {
            writeln!(out, "{} {} {} {}", l.qty, l.name, import_set_code(l.set), l.number).unwrap();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_sections_keeps_image_order_and_maps_promo_codes() {
        let line = |qty, name, set, number, category| DeckLine { qty, name, set, number, category };
        // Image order interleaves categories; output must regroup them.
        let lines = [
            line(10, "Grass Energy", "MEE", "9", "energy"),
            line(4, "Ultra Ball", "MEG", "131", "trainer"),
            line(1, "Pecharunt", "SVP", "149", "pokemon"),
            line(4, "Teal Mask Ogerpon ex", "TWM", "25", "pokemon"),
            line(2, "Boss's Orders", "MEG", "114", "trainer"),
        ];
        assert_eq!(
            ptcgl_text(&lines),
            "Pokémon: 5\n1 Pecharunt PR-SV 149\n4 Teal Mask Ogerpon ex TWM 25\n\
             Trainer: 6\n4 Ultra Ball MEG 131\n2 Boss's Orders MEG 114\n\
             Energy: 10\n10 Grass Energy MEE 9\n"
        );
    }
}
