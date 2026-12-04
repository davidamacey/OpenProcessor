package io.github.davidamacey.cropwright

import android.app.Application
import androidx.work.Configuration
import io.github.davidamacey.cropwright.core.PlatformVerifier
import io.github.davidamacey.cropwright.support.LiveEnvironment
import io.github.davidamacey.cropwright.support.liveEnvironment

class CropwrightApp :
  Application(),
  Configuration.Provider {
  /** One environment per process: the sign-in's browser requests have one channel. */
  val live: LiveEnvironment by lazy { liveEnvironment(this) }

  /**
   * WorkManager's own job ids stay in 0..999 so they never meet the "Back up now" job's fixed id
   * (https://developer.android.com/develop/background-work/background-tasks/persistent/configuration/custom-configuration).
   */
  override val workManagerConfiguration: Configuration =
    Configuration
      .Builder()
      .setJobSchedulerJobIdRange(0, 1000)
      .build()

  override fun onCreate() {
    super.onCreate()
    // The core checks server certificates with Android's own trust manager; it needs the Context once,
    // before any networking, and here also in a process a background job started.
    PlatformVerifier.install(this)
  }
}
