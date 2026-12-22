package io.github.davidamacey.cropwright.ui.root

import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.emptyPreferences
import io.github.davidamacey.cropwright.backup.BackupGate
import io.github.davidamacey.cropwright.core.AuthMethod
import io.github.davidamacey.cropwright.core.AuthStatus
import io.github.davidamacey.cropwright.core.Backup
import io.github.davidamacey.cropwright.core.Cache
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.CoreConfig
import io.github.davidamacey.cropwright.core.CoreInterface
import io.github.davidamacey.cropwright.core.DeviceInfo
import io.github.davidamacey.cropwright.core.DevicePlatform
import io.github.davidamacey.cropwright.core.DeviceStatus
import io.github.davidamacey.cropwright.core.DirectoryInterface
import io.github.davidamacey.cropwright.core.PairingPreview
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.core.ServerConfig
import io.github.davidamacey.cropwright.core.ServerLibrary
import io.github.davidamacey.cropwright.support.AppPaths
import io.github.davidamacey.cropwright.support.ConnectRequest
import io.github.davidamacey.cropwright.support.DeviceFacts
import io.github.davidamacey.cropwright.support.DeviceSettings
import io.github.davidamacey.cropwright.support.PlainStore
import io.github.davidamacey.cropwright.support.SecretStore
import io.github.davidamacey.cropwright.support.SignInStarter
import io.mockk.coEvery
import io.mockk.every
import io.mockk.mockk
import java.io.File
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestCoroutineScheduler

/** A DataStore that lives in memory, so the model's tests run entirely on the test scheduler. */
class InMemoryPreferences : DataStore<Preferences> {
  private val state = MutableStateFlow(emptyPreferences())
  override val data: Flow<Preferences> = state

  override suspend fun updateData(transform: suspend (t: Preferences) -> Preferences): Preferences =
    transform(state.value).also { state.value = it }
}

class FakeSecrets : SecretStore {
  val held = mutableMapOf<String, String>()

  override suspend fun read(account: String) = held[account]

  override suspend fun write(
    account: String,
    value: String,
  ) {
    held[account] = value
  }

  override suspend fun remove(account: String) {
    held.remove(account)
  }
}

class FakePlain : PlainStore {
  val held = mutableMapOf<String, String>()

  override suspend fun get(key: String) = held[key]

  override suspend fun put(
    key: String,
    value: String,
  ) {
    held[key] = value
  }

  override suspend fun remove(key: String) {
    held.remove(key)
  }
}

class FakePaths(
  private val root: File,
) : AppPaths {
  override fun data(library: String?) = File(root, "data/${library ?: "connect"}")

  override fun cache(library: String?) = File(root, "cache/${library ?: "connect"}")

  override fun removeAll() {
    root.deleteRecursively()
  }
}

/** What a directory answers; each call returns the current result or throws it. */
class FakeDirectory : DirectoryInterface {
  var status: Result<AuthStatus> = Result.success(offered())
  var libraries: Result<List<ServerLibrary>> = Result.success(listOf(FAMILY))
  var forget: Result<DeviceStatus> = Result.success(DEVICE_STATUS)
  val forgotten = mutableListOf<Pair<String, String>>()

  /** What each forget asked for: whether the key stays. */
  val kept = mutableListOf<Boolean>()

  /** Like the server: a forget that does not ask to keep the key ends it, and the key answers 401 after. */
  var keyEnded = false
  var onForget: suspend () -> Unit = {}

  var revoke: Result<Unit> = Result.success(Unit)

  /** How often the phone asked to end the key it holds. */
  var revokes = 0
  var onRevoke: suspend () -> Unit = {}
  var heldCredential: String? = null
  var preview: Result<PairingPreview> = Result.success(PAIRING_PREVIEW)
  var claim: Result<Unit> = Result.success(Unit)

  /** What each poll answers, in order; the last one repeats. */
  var tokens: List<Result<String>> = listOf(Result.success("op_paired_key"))
  val claims = mutableListOf<PairingClaim>()
  val polls = mutableListOf<Pair<String, String>>()

  data class PairingClaim(
    val code: String,
    val deviceName: String,
    val platform: DevicePlatform,
    val challenge: String,
  )

  override suspend fun pairingPreview(
    code: String,
    cancel: CancelToken,
  ) = preview.getOrThrow()

  override suspend fun pairingClaim(
    code: String,
    deviceName: String,
    platform: DevicePlatform,
    challenge: String,
    cancel: CancelToken,
  ) {
    claims += PairingClaim(code, deviceName, platform, challenge)
    claim.getOrThrow()
  }

  override suspend fun pairingToken(
    code: String,
    codeVerifier: String,
    cancel: CancelToken,
  ): String {
    polls += code to codeVerifier
    return tokens[minOf(polls.size - 1, tokens.size - 1)].getOrThrow()
  }

  override suspend fun authStatus(cancel: CancelToken) = status.getOrThrow()

  override suspend fun listLibraries(cancel: CancelToken) =
    if (keyEnded) throw refused(401, "The key is revoked.") else libraries.getOrThrow()

  override suspend fun forgetDevice(
    library: String,
    deviceId: String,
    keepKey: Boolean,
    cancel: CancelToken,
  ): DeviceStatus {
    forgotten += library to deviceId
    kept += keepKey
    onForget()
    return forget.getOrThrow().also { if (!keepKey) keyEnded = true }
  }

  override suspend fun revokeOwnKey(cancel: CancelToken) {
    revokes += 1
    onRevoke()
    revoke.getOrThrow()
    keyEnded = true
  }

  override fun setCredential(secret: String?) {
    heldCredential = secret
  }

  companion object {
    val FAMILY = ServerLibrary(slug = "family", displayName = "Family photos")
    val PAIRING_PREVIEW = PairingPreview(account = "Anna", library = "Family photos", project = "family")
    val DEVICE_STATUS =
      DeviceStatus(state = "waiting", stateLabel = "waiting", backedUp = 0u, waiting = 0u, failed = 0u)

    fun offered(vararg methods: AuthMethod) =
      AuthStatus(
        setupRequired = false,
        setupMessage = null,
        methods = methods.toList().ifEmpty { listOf(AuthMethod("Password", "password", true, null)) },
      )
  }
}

fun refused(
  status: Int,
  sentence: String,
) = PhoneException.Refused(status.toUShort(), "credential_refused", sentence)

/** The pieces of one AppModel, with the core mocked: the connector (library empty) and the opened one. */
class ModelRig(
  scheduler: TestCoroutineScheduler,
  private val folder: File,
  private val pairing: PairingTiming = PairingTiming(intervalMs = 1_000, windowMs = 60_000),
) {
  val secrets = FakeSecrets()
  val plain = FakePlain()
  val directory = FakeDirectory()
  val connector = mockk<CoreInterface>(relaxed = true)
  val opened = mockk<CoreInterface>(relaxed = true)
  val backup = mockk<Backup>(relaxed = true)
  val cache = mockk<Cache>(relaxed = true)
  val reports = mutableListOf<DeviceInfo>()
  val opens = mutableListOf<CoreConfig>()
  val requests = mutableListOf<ConnectRequest>()
  val verifiers = mutableListOf<String>()
  val directoriesOpened = mutableListOf<Pair<String, String?>>()
  val pinsUsed = mutableListOf<String?>()
  val settings = DeviceSettings(InMemoryPreferences())
  val backups = BackupGate()

  /** Told when the model ends the queued "Back up now". */
  var onQueuedBackupsCancelled: () -> Unit = {}

  /** What the browser step does: the redirect it returns at once (a stub), or null (the real browser). */
  var browser: (ConnectRequest) -> String? = { request ->
    "io.github.davidamacey.cropwright://connect?code=code-1&state=${request.state}"
  }

  private val cancel = mockk<CancelToken>(relaxed = true)
  private val dispatcher = StandardTestDispatcher(scheduler)

  init {
    coEvery { connector.exchangeCode(any(), capture(verifiers), any()) } returns "op_secret"
    coEvery { opened.serverConfig(any()) } returns mockk<ServerConfig>(relaxed = true)
    every { opened.backup() } returns backup
    every { opened.cache() } returns cache
    coEvery { backup.reportDevice(capture(reports), any()) } returns FakeDirectory.DEVICE_STATUS
  }

  /** A phone that was signed in before: the server and the device key are held. */
  fun signedInBefore(library: String? = null) {
    secrets.held["device-key"] = "op_secret"
    plain.held["server_url"] = "https://photos.example.org"
    if (library != null) {
      plain.held["library_slug"] = library
      plain.held["library_name"] = "Family photos"
    }
  }

  fun environment() =
    AppEnvironment(
      secrets = secrets,
      stored = plain,
      settings = settings,
      paths = FakePaths(File(folder, "app")),
      device = DeviceFacts("Pixel", "16", "0.1.0"),
      directory = { server, credential, pin ->
        directoriesOpened += server to credential
        pinsUsed += pin
        directory
      },
      openCore = { config ->
        opens += config
        if (config.library.isEmpty()) connector else opened
      },
      newCancel = { cancel },
      backups = backups,
      cancelQueuedBackups = { onQueuedBackupsCancelled() },
      signIn =
        SignInStarter { request ->
          requests += request
          browser(request)
        },
      io = dispatcher,
      pairing = pairing,
    )
}
