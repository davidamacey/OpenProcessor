package io.github.davidamacey.cropwright.core

import android.content.Context

/**
 * Hands the app's [Context] to the core's TLS verifier.
 *
 * The core checks server certificates with Android's own trust manager through
 * rustls-platform-verifier, which needs the JVM and a Context once, before any networking. Call
 * [install] from `Application.onCreate` (not from an Activity), so that a process the system
 * started for a background job has it too. Calling it again changes nothing.
 *
 * See https://github.com/rustls/rustls-platform-verifier#crate-initialization.
 */
object PlatformVerifier {
  init {
    System.loadLibrary("op_phone_ffi")
  }

  /** Stores the JVM and the application context for the verifier; throws RuntimeException on failure. */
  @JvmStatic
  private external fun installVerifier(context: Context)

  /** Installs the verifier with the application context of [context]. */
  fun install(context: Context) = installVerifier(context.applicationContext)
}
