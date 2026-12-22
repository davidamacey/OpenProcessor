package io.github.davidamacey.cropwright.ui.root

import io.github.davidamacey.cropwright.backup.BackupGate
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.CoreConfig
import io.github.davidamacey.cropwright.core.CoreInterface
import io.github.davidamacey.cropwright.core.DirectoryInterface
import io.github.davidamacey.cropwright.support.AppPaths
import io.github.davidamacey.cropwright.support.DeviceFacts
import io.github.davidamacey.cropwright.support.DeviceSettings
import io.github.davidamacey.cropwright.support.PlainStore
import io.github.davidamacey.cropwright.support.SecretStore
import io.github.davidamacey.cropwright.support.SignInStarter
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers

/**
 * How the app polls for approval (RFC 8628 section 3.5): the milliseconds between asks, and the milliseconds after
 * which it gives up. The server's code lives five minutes; a test shortens both.
 */
data class PairingTiming(
  val intervalMs: Long = 5_000,
  val windowMs: Long = 330_000,
)

/** Everything the model needs from outside, so a test or stub mode swaps one part. */
data class AppEnvironment(
  val secrets: SecretStore,
  val stored: PlainStore,
  val settings: DeviceSettings,
  val paths: AppPaths,
  val device: DeviceFacts,
  /**
   * The calls that need no library, for the server at `server` (and its key, once there is one); `pin` is the
   * certificate key the connect code carried, or null for the system's trust.
   */
  val directory: (server: String, credential: String?, pin: String?) -> DirectoryInterface,
  /** Opens the core of one library; blocking (a database is opened), so the model calls it off the main thread. */
  val openCore: (CoreConfig) -> CoreInterface,
  val newCancel: () -> CancelToken,
  val signIn: SignInStarter,
  /** The process's backup runs and reports; leaving a library stops them. */
  val backups: BackupGate = BackupGate(),
  /** Ends a "Back up now" the system still holds; the gate only knows what already runs. */
  val cancelQueuedBackups: () -> Unit,
  /** Runs once before the model reads what is stored (stub mode seeds its start state here). */
  val beforeStart: suspend () -> Unit = {},
  /** Holds the next step of a stubbed flow so its loading state can be looked at. */
  val pause: suspend () -> Unit = {},
  val io: CoroutineDispatcher = Dispatchers.IO,
  val pairing: PairingTiming = PairingTiming(),
)
