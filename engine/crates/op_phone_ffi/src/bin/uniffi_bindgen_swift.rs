//! The Swift bindings generator, which also makes the header and the xcframework's modulemap:
//! see `phone/ios/scripts/build_core.sh` and
//! <https://mozilla.github.io/uniffi-rs/latest/swift/uniffi-bindgen-swift.html>.

fn main() {
    uniffi::uniffi_bindgen_swift();
}
