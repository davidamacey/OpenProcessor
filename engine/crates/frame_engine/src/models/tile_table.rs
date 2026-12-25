//! The tile table of `OP_FRAME_ENGINE_TILE_TABLE`: the block tiles of the `rust` executor's FP16
//! convolutions as timed on one card ([`TuneTable`]; `yolors sweep` and `yolors tune --write`
//! write it). The file is read once with the settings, refused at start for any other card, and
//! named in the start log with the test arms it turns on. A tile changes how a convolution is cut
//! into blocks, never an answer (`gpu_nn::net::tune`).

use std::path::{Path, PathBuf};

use gpu_nn::net::tune::{TableCard, TuneFileError, TuneTable};

use super::config::TILE_TABLE;
use crate::pyfmt::repr_str;

/// The table of the file the setting names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileTableFile {
    path: PathBuf,
    table: TuneTable,
}

impl TileTableFile {
    /// Reads the table at `path`.
    ///
    /// # Errors
    ///
    /// The refusal text, naming the setting and the file, for a file that cannot be read or is
    /// not a table.
    pub(super) fn read(path: PathBuf) -> Result<Self, String> {
        match TuneTable::read(&path) {
            Ok(table) => Ok(Self { path, table }),
            Err(why) => Err(refusal(&path, &why)),
        }
    }

    /// The table to lower the sessions of the running `card` with, logged as the one in force.
    ///
    /// # Errors
    ///
    /// The refusal text, naming the setting, the file and both cards, for a table of another card.
    pub fn for_card(&self, card: &TableCard) -> Result<TuneTable, String> {
        self.table
            .check_card(card)
            .map_err(|why| refusal(&self.path, &why))?;
        tracing::info!("{}", self.in_force(card));
        Ok(self.table.clone())
    }

    /// What the start logs: the file, its rows, the card, the test arms and who reads the table.
    fn in_force(&self, card: &TableCard) -> String {
        let arms: Vec<&str> = self.table.arms().collect();
        let arms = if arms.is_empty() {
            "none".to_owned()
        } else {
            arms.join(", ")
        };
        format!(
            "tile table {}: {} rows for {card}, test arms: {arms}. The FP16 convolutions of the \
             YOLO, face and OCR (text) networks on the rust executor are lowered with it; the PE \
             and MobileCLIP encoders and the plate reader keep the built-in rule",
            self.path.display(),
            self.table.len()
        )
    }
}

fn refusal(path: &Path, why: &TuneFileError) -> String {
    format!(
        "{TILE_TABLE}={}: {why}",
        repr_str(&path.display().to_string())
    )
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use gpu_nn::kernels::convmma::Tile;
    use gpu_nn::net::Program;
    use gpu_nn::net::cuda::{Op, launches_fp16};
    use gpu_nn::net::fp16::Fp16Program;
    use gpu_nn::net::session::arena_fp16;
    use gpu_nn::net::tune::{BatchBucket, ConvKey, Tiles, layer_keys};
    use yolors::arch::{Spec, lower};
    use yolors::manifest::Manifest;

    use super::*;
    use crate::models::NativeSettings;
    use crate::settings::Env;

    fn card(name: &str, compute_capability: &str) -> TableCard {
        TableCard {
            name: name.to_owned(),
            compute_capability: compute_capability.to_owned(),
        }
    }

    fn own() -> TableCard {
        card("NVIDIA RTX A6000", "8.6")
    }

    /// A table of [`own`] with one measured row.
    fn measured() -> TuneTable {
        let mut table = TuneTable::for_card(own());
        let key = ConvKey {
            c_in: 64,
            c_out: 128,
            k: 3,
            stride: 1,
            pad: 1,
            out_hw: (80, 80),
            residual: false,
        };
        table.record(key, BatchBucket::Few, Tile::T32x32);
        table
    }

    fn read(path: &str) -> Result<NativeSettings, String> {
        let map = HashMap::from([(TILE_TABLE.to_owned(), path.to_owned())]);
        let lookup = move |name: &str| map.get(name).cloned();
        NativeSettings::read(&Env(&lookup)).map_err(|e| e.to_string())
    }

    /// A file holding `text`, and its path. The folder lives as long as the first value.
    fn file(text: &str) -> (tempfile::TempDir, String) {
        let dir = tempfile::tempdir().expect("a folder");
        let path = dir.path().join("tiles.json");
        std::fs::write(&path, text).expect("written");
        let path = path.display().to_string();
        (dir, path)
    }

    fn written(table: &TuneTable) -> (tempfile::TempDir, String) {
        file(&table.to_json().expect("a table of a card"))
    }

    #[test]
    fn with_no_setting_there_is_no_table_and_the_rule_is_used() {
        assert_eq!(NativeSettings::default().tile_table, None);
        for unset in ["", "  "] {
            assert_eq!(read(unset).expect("reads").tile_table, None);
        }
    }

    #[test]
    fn a_table_of_the_running_card_is_the_one_the_sessions_take() {
        let (_dir, path) = written(&measured());
        let setting = read(&path).expect("reads").tile_table.expect("a table");
        assert_eq!(setting.for_card(&own()), Ok(measured()));
    }

    /// The tiles of the tensor-core launches of the small test detector, lowered for eight images
    /// with `table`.
    fn lowered_tiles(program: &Program, table: &TuneTable) -> Vec<Tile> {
        let fp = Fp16Program::new(program).expect("an FP16 form");
        let arena = arena_fp16(&fp, 8).expect("an arena");
        let plan = launches_fp16(&fp, &arena, 8, &Tiles(table)).expect("lowers");
        plan.ops
            .iter()
            .filter_map(|op| match op {
                Op::ConvMma(conv) => Some(conv.tile),
                _ => None,
            })
            .collect()
    }

    /// The seam where a session's tiles are chosen: the table the engine read, handed to the FP16
    /// lowering as the family loaders hand it, decides the tile of the launches the rule would cut
    /// otherwise. The loaders' own calls need a card.
    #[test]
    fn the_table_the_engine_read_decides_the_tiles_of_the_lowered_convolutions() {
        let folder =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../yolors/tests/fixtures/tiny_detect_v5");
        let manifest = Manifest::read(&folder).expect("model.json");
        let spec = Spec::from_manifest(&manifest).expect("the architecture");
        let program = lower(&spec, manifest.input_hw().expect("a size"))
            .expect("lowers")
            .program;
        let forced = Tile::T64x64W8;
        let mut table = TuneTable::for_card(own());
        for key in layer_keys(&program) {
            table.record(key, BatchBucket::Few, forced);
        }
        let (_dir, path) = written(&table);
        let setting = read(&path).expect("reads").tile_table.expect("a table");
        let taken = setting.for_card(&own()).expect("this card");

        let ruled = lowered_tiles(&program, &TuneTable::new());
        assert!(
            ruled.iter().any(|tile| *tile != forced),
            "the rule already takes the forced tile everywhere: {ruled:?}"
        );
        assert_eq!(lowered_tiles(&program, &taken), vec![forced; ruled.len()]);
    }

    #[test]
    fn a_file_that_is_missing_or_no_table_refuses_the_start_naming_it() {
        let (_malformed, malformed) = file("not json");
        let (_bare, bare) = file("[]");
        let armed = measured()
            .to_json()
            .expect("json")
            .replace("\"test_arms\": []", "\"test_arms\": [\"no_such_arm\"]");
        let (_armed, armed) = file(&armed);
        let dir = tempfile::tempdir().expect("a folder");
        let missing = dir.path().join("absent.json").display().to_string();
        for (path, want) in [
            (malformed, "not a tune table"),
            (bare, "format"),
            (armed, "no_such_arm"),
            (missing, "cannot read"),
        ] {
            let why = read(&path).expect_err(want);
            assert!(
                why.contains(TILE_TABLE) && why.contains(&path) && why.contains(want),
                "{want}: {why}"
            );
        }
    }

    #[test]
    fn a_relative_path_is_refused() {
        let why = read("tiles.json").expect_err("relative");
        assert!(
            why.contains(TILE_TABLE) && why.contains("absolute"),
            "{why}"
        );
    }

    #[test]
    fn a_table_of_another_card_is_refused_naming_both_cards() {
        let (_dir, path) = written(&measured());
        let setting = read(&path).expect("reads").tile_table.expect("a table");
        for running in [
            card("NVIDIA GeForce RTX 3080 Ti", "8.6"),
            card("NVIDIA RTX A6000", "8.0"),
        ] {
            let why = setting.for_card(&running).expect_err("another card");
            for part in [
                TILE_TABLE.to_owned(),
                path.clone(),
                own().to_string(),
                running.to_string(),
            ] {
                assert!(why.contains(&part), "{part}: {why}");
            }
        }
    }

    #[test]
    fn the_start_names_the_file_its_rows_and_who_reads_them() {
        let (_dir, path) = written(&measured());
        let setting = read(&path).expect("reads").tile_table.expect("a table");
        let line = setting.in_force(&own());
        for part in [
            path.as_str(),
            "1 rows",
            "NVIDIA RTX A6000 (compute capability 8.6)",
            "test arms: none",
            "YOLO, face and OCR (text)",
            "plate reader keep the built-in rule",
        ] {
            assert!(line.contains(part), "{part}: {line}");
        }
    }

    /// Delete this test with the arm (`fam-gate`, or the commit that drops `gate_apart`).
    #[test]
    fn a_test_arm_of_the_table_is_named_at_start() {
        let mut table = measured();
        table.add_arm("gate_apart").expect("a known arm");
        let (_dir, path) = written(&table);
        let setting = read(&path).expect("reads").tile_table.expect("a table");
        let line = setting.in_force(&own());
        assert!(line.contains("test arms: gate_apart"), "{line}");
    }
}
