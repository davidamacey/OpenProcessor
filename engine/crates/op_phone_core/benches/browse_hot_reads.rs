//! Time of the two hot browse reads (the month list and one 200-row timeline page) over a hundred
//! thousand photos. A plain `main` (`harness = false`), as the cargo book describes for a benchmark
//! target (<https://doc.rust-lang.org/cargo/reference/cargo-targets.html#the-harness-field>); run it
//! with `cargo bench -p op_phone_core --bench browse_hot_reads`. It prints times and asserts
//! nothing: what the reads return is checked by `tests/browse.rs`.

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    reason = "a benchmark main: clippy.toml allows unwrap only inside #[test] functions, and the times are its output"
)]

use std::time::Instant;

use op_phone_core::store::browse;

#[path = "../tests/browse_seed/mod.rs"]
mod browse_seed;

fn main() {
    let (_dir, _path, _store, reader, _rows) = browse_seed::seeded_photos(100_000, 120, 99_970);
    let c = reader.conn();
    let started = Instant::now();
    let months = browse::months(c).unwrap();
    let months_time = started.elapsed();
    let started = Instant::now();
    let page = browse::timeline_page(c, &months[10].month, None, 200).unwrap();
    println!(
        "100000 photos: months ({} rows) {months_time:?}, a 200-row page ({} rows) {:?}",
        months.len(),
        page.items.len(),
        started.elapsed()
    );
}
