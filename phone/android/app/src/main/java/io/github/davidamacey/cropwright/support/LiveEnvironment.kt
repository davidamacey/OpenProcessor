package io.github.davidamacey.cropwright.support

import android.content.Context
import android.os.Build
import android.provider.Settings
import androidx.datastore.preferences.preferencesDataStore
import io.github.davidamacey.cropwright.BuildConfig
import io.github.davidamacey.cropwright.backup.BackupNow
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.Core
import io.github.davidamacey.cropwright.core.Directory
import io.github.davidamacey.cropwright.ui.root.AppEnvironment
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.receiveAsFlow

// One DataStore per file for the whole process (the delegate is the documented way to hold that rule).
private val Context.secretsStore by preferencesDataStore(name = "secrets")
private val Context.plainStore by preferencesDataStore(name = "plain")
private val Context.settingsStore by preferencesDataStore(name = "settings")

/** The environment of the running app and the browser requests its sign-in makes (the activity opens them). */
class LiveEnvironment(
  val environment: AppEnvironment,
  val browserRequests: Flow<String>,
)

fun liveEnvironment(context: Context): LiveEnvironment {
  val app = context.applicationContext
  val requests = Channel<String>(Channel.BUFFERED)
  val name = Settings.Global.getString(app.contentResolver, Settings.Global.DEVICE_NAME) ?: Build.MODEL
  val environment =
    AppEnvironment(
      secrets = EncryptedSecretStore(app.secretsStore, AesGcmCipher { KeystoreKey.get() }),
      stored = DataStorePlainStore(app.plainStore),
      settings = DeviceSettings(app.settingsStore),
      paths = ContextPaths(app),
      device = DeviceFacts(name, Build.VERSION.RELEASE, BuildConfig.VERSION_NAME),
      directory = { server, credential, pin -> Directory.open(server, credential, pin) },
      openCore = { Core.open(it) },
      newCancel = { CancelToken() },
      cancelQueuedBackups = { BackupNow.cancelAll(app) },
      signIn =
        SignInStarter { request ->
          requests.send(request.url())
          null
        },
    )
  return LiveEnvironment(environment, requests.receiveAsFlow())
}
