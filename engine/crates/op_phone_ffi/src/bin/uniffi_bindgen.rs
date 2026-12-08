//! The bindings generator for Kotlin and the other languages: `cargo run -p op_phone_ffi
//! --features bindgen --bin uniffi-bindgen generate --library <built library> --language kotlin
//! --out-dir <dir>` (<https://mozilla.github.io/uniffi-rs/latest/tutorial/foreign_language_bindings.html>).

fn main() {
    uniffi::uniffi_bindgen_main();
}
