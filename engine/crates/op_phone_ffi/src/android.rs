//! Android only: the one JNI entry point of the library, which hands the app's `Context` to the
//! platform certificate verifier.
//!
//! The core's HTTP client (reqwest with rustls) takes its trust roots from
//! `rustls-platform-verifier`, which on Android asks the system's trust manager through the JVM.
//! It needs a `Context` once, before any networking: the Kotlin `PlatformVerifier.install` calls
//! this from `Application.onCreate`, so a process started by a job already has it. Docs read:
//! <https://github.com/rustls/rustls-platform-verifier#crate-initialization> and
//! <https://docs.rs/jni/0.22.4/jni/attr.jni_mangle.html>.

use jni::EnvUnowned;
use jni::errors::ThrowRuntimeExAndDefault;
use jni::jni_mangle;
use jni::objects::{JClass, JObject};

/// `PlatformVerifier.installVerifier(context)`: store the JVM and the context for the verifier. A failure
/// is thrown into the JVM as a `RuntimeException`.
#[jni_mangle("io.github.davidamacey.cropwright.core.PlatformVerifier")]
pub fn install_verifier<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    context: JObject<'caller>,
) {
    unowned_env
        .with_env(|env| rustls_platform_verifier::android::init_with_env(env, context))
        .resolve::<ThrowRuntimeExAndDefault>();
}
