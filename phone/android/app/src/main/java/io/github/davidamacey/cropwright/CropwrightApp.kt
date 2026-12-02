package io.github.davidamacey.cropwright

import android.app.Application
import io.github.davidamacey.cropwright.core.PlatformVerifier
import io.github.davidamacey.cropwright.support.LiveEnvironment
import io.github.davidamacey.cropwright.support.liveEnvironment

class CropwrightApp : Application() {
  /** One environment per process: the sign-in's browser requests have one channel. */
  val live: LiveEnvironment by lazy { liveEnvironment(this) }

  override fun onCreate() {
    super.onCreate()
    // The core checks server certificates with Android's own trust manager; it needs the Context once,
    // before any networking, and here also in a process a background job started.
    PlatformVerifier.install(this)
  }
}
