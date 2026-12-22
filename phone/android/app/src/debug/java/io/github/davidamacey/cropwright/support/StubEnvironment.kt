package io.github.davidamacey.cropwright.support

import android.content.Context
import android.content.Intent
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.Core
import io.github.davidamacey.cropwright.core.DevicePlatform
import io.github.davidamacey.cropwright.core.Directory
import io.github.davidamacey.cropwright.core.DirectoryInterface
import io.github.davidamacey.cropwright.core.StubScenario
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.emptyFlow

/** The environment of stub mode when the intent asks for it (`StubLaunch`), else `null`: debug builds only. */
@Suppress("DEPRECATION") // Bundle.get(key): the extras are strings, floats and booleans, whatever adb sends
fun stubEnvironment(
  context: Context,
  intent: Intent,
): LiveEnvironment? {
  val extras = intent.extras
  val stub =
    StubLaunch.parse(extras?.keySet()?.associateWith { extras.getString(it) ?: extras.get(it) } ?: return null)
      ?: return null
  val real = liveEnvironment(context).environment
  val environment =
    real.copy(
      directory = { _, _, _ -> StubDirectory(stub) },
      openCore = { config ->
        // the opened library's core fails only at the register step; the connect core never does
        val scenario =
          if (config.library.isNotEmpty() &&
            stub.stage == StubLaunch.Stage.Register
          ) {
            stub.scenario
          } else {
            StubScenario.FULL
          }
        Core.openStub(config.dataDir, config.cacheDir, config.deviceId, scenario)
      },
      signIn =
        SignInStarter { request ->
          delay(stub.delayMs)
          "${ConnectRequest.CALLBACK_SCHEME}://connect?code=stub-code&state=${request.state}"
        },
      pause = { delay(stub.delayMs) },
      beforeStart = {
        if (stub.reset) {
          real.secrets.remove(SecretAccount.DEVICE_KEY)
          real.secrets.remove(SecretAccount.DEVICE_ID)
          real.secrets.remove(SecretAccount.PENDING_SIGN_IN)
          listOf("server_url", "library_slug", "library_name").forEach { real.stored.remove(it) }
          real.settings.forget()
          real.paths.removeAll()
        }
        seed(stub, real)
      },
    )
  return LiveEnvironment(environment, emptyFlow())
}

/** Where a stubbed start begins: signed in (the library step) or in the tabs. */
private suspend fun seed(
  stub: StubLaunch,
  env: io.github.davidamacey.cropwright.ui.root.AppEnvironment,
) {
  if (stub.start == StubLaunch.Start.Connect || env.secrets.read(SecretAccount.DEVICE_KEY) != null) return
  env.secrets.write(SecretAccount.DEVICE_KEY, StubLaunch.SEEDED_SECRET)
  env.stored.put("server_url", StubLaunch.SEEDED_SERVER)
  if (stub.start == StubLaunch.Start.Tabs) {
    env.stored.put("library_slug", StubLaunch.SEEDED_LIBRARY)
    env.stored.put("library_name", StubLaunch.SEEDED_LIBRARY_NAME)
  }
}

/**
 * The directory of stub mode: the core's stub directory, except that at the stage the person asked for it answers
 * as the chosen scenario (refusing, offline, empty); at every other stage the full server answers.
 */
private class StubDirectory(
  private val stub: StubLaunch,
) : DirectoryInterface {
  private val full = Directory.openStub(StubScenario.FULL)
  private val chosen = Directory.openStub(stub.scenario)

  private suspend fun at(stage: StubLaunch.Stage): DirectoryInterface {
    delay(stub.delayMs)
    return if (stub.stage == stage) chosen else full
  }

  override suspend fun authStatus(cancel: CancelToken) = at(StubLaunch.Stage.Status).authStatus(cancel)

  override suspend fun listLibraries(cancel: CancelToken) = at(StubLaunch.Stage.Libraries).listLibraries(cancel)

  override suspend fun forgetDevice(
    library: String,
    deviceId: String,
    keepKey: Boolean,
    cancel: CancelToken,
  ) = at(StubLaunch.Stage.Register).forgetDevice(library, deviceId, keepKey, cancel)

  override suspend fun revokeOwnKey(cancel: CancelToken) = at(StubLaunch.Stage.Register).revokeOwnKey(cancel)

  override suspend fun pairingPreview(
    code: String,
    cancel: CancelToken,
  ) = at(StubLaunch.Stage.Status).pairingPreview(code, cancel)

  override suspend fun pairingClaim(
    code: String,
    deviceName: String,
    platform: DevicePlatform,
    challenge: String,
    cancel: CancelToken,
  ) = at(StubLaunch.Stage.Status).pairingClaim(code, deviceName, platform, challenge, cancel)

  override suspend fun pairingToken(
    code: String,
    codeVerifier: String,
    cancel: CancelToken,
  ) = at(StubLaunch.Stage.Status).pairingToken(code, codeVerifier, cancel)

  override fun setCredential(secret: String?) = Unit
}
