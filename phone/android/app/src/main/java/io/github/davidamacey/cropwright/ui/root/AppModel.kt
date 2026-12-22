package io.github.davidamacey.cropwright.ui.root

import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.core.AuthStatus
import io.github.davidamacey.cropwright.core.CoreConfig
import io.github.davidamacey.cropwright.core.CoreInterface
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.core.ServerLibrary
import io.github.davidamacey.cropwright.status.DeviceReport
import io.github.davidamacey.cropwright.support.ConnectPayload
import io.github.davidamacey.cropwright.support.ConnectRequest
import io.github.davidamacey.cropwright.support.ConnectResult
import io.github.davidamacey.cropwright.support.DeviceSettingsValues
import io.github.davidamacey.cropwright.support.Pkce
import io.github.davidamacey.cropwright.support.SecretAccount
import io.github.davidamacey.cropwright.support.ServerAddress
import io.github.davidamacey.cropwright.support.UiText
import java.util.UUID
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json

enum class Phase { Starting, Connect, ChooseLibrary, Registering, Ready }

sealed interface ConnectState {
  data object Empty : ConnectState

  data object Checking : ConnectState

  data class Failed(
    val sentence: UiText,
  ) : ConnectState

  /** The server is ready; `lines` are the served names of the sign-in methods and the reasons of those not offered. */
  data class Offered(
    val lines: List<String>,
  ) : ConnectState

  data object SigningIn : ConnectState

  /** The scanned code names an account and a library; the person says whether to join. */
  data class Confirm(
    val library: String,
    val account: String,
  ) : ConnectState

  /** This phone asked to join and the computer has not answered yet. */
  data class AwaitingApproval(
    val library: String,
  ) : ConnectState
}

sealed interface LibrariesState {
  data object Loading : LibrariesState

  data class Failed(
    val sentence: UiText,
  ) : LibrariesState

  data class Loaded(
    val libraries: List<ServerLibrary>,
  ) : LibrariesState
}

sealed interface RegistrationState {
  data object Working : RegistrationState

  data class Failed(
    val sentence: UiText,
  ) : RegistrationState
}

data class AppState(
  val phase: Phase = Phase.Starting,
  val address: String = "",
  val connect: ConnectState = ConnectState.Empty,
  val libraries: LibrariesState = LibrariesState.Loading,
  val registration: RegistrationState = RegistrationState.Working,
  val server: String = "",
  val libraryName: String? = null,
  val librarySlug: String? = null,
  val deviceId: String = "",
  val signOutIssue: UiText? = null,
  /** A sign-out is on its way: the library list says so and takes no choice. */
  val signingOut: Boolean = false,
  val changeLibraryIssue: UiText? = null,
  val cacheIssue: UiText? = null,
)

/** A sign-in that was sent to the browser and has not come back: kept in the secret store, so a killed process finishes it. */
@Serializable
private data class PendingSignIn(
  val server: String,
  val verifier: String,
  val state: String,
  val library: String?,
  val pin: String?,
)

/**
 * The connect flow and what it leaves behind: the server, the device key, the chosen library and the open core.
 * Screens read [state]; every server answer reaches it through the core. The commands run on [scope].
 */
class AppModel(
  private val env: AppEnvironment,
  private val scope: CoroutineScope,
) {
  private val mutableState = MutableStateFlow(AppState())
  val state: StateFlow<AppState> = mutableState

  /** The open core of the chosen library; the lanes after this one read and extend what it offers. */
  var core: CoreInterface? = null
    private set

  private var libraryHint: String? = null

  /** The certificate key the scanned code carried for the server in use (null: the system's trust). */
  private var serverPin: String? = null
  private var scannedServer: String? = null
  private var lastOffered: ConnectState.Offered? = null

  /** The scanned pairing code, kept from the preview until the pairing ends one way or another. */
  private var pairingCode: String? = null
  private var pairingJob: Job? = null
  private val json = Json { ignoreUnknownKeys = true }

  fun start() {
    scope.launch {
      env.beforeStart()
      resumeFromStorage()
    }
  }

  // region stored state

  private suspend fun deviceId(): String {
    env.secrets.read(SecretAccount.DEVICE_ID)?.let { return it }
    val made = UUID.randomUUID().toString()
    env.secrets.write(SecretAccount.DEVICE_ID, made)
    return made
  }

  private suspend fun resumeFromStorage() {
    val server = env.stored.get(Stored.SERVER)
    if (server == null || env.secrets.read(SecretAccount.DEVICE_KEY) == null) {
      mutableState.update { it.copy(phase = Phase.Connect) }
      return
    }
    serverPin = env.stored.get(Stored.SERVER_PIN)
    val slug = env.stored.get(Stored.LIBRARY)
    val name = env.stored.get(Stored.LIBRARY_NAME)
    mutableState.update { it.copy(server = server, address = server, libraryName = name, librarySlug = slug) }
    if (slug == null) {
      mutableState.update { it.copy(phase = Phase.ChooseLibrary, libraries = LibrariesState.Loading) }
      loadLibrariesNow()
      return
    }
    try {
      core = openCore(slug, env.secrets.read(SecretAccount.DEVICE_KEY))
      mutableState.update { it.copy(phase = Phase.Ready, deviceId = deviceId()) }
    } catch (_: PhoneException) {
      mutableState.update { it.copy(phase = Phase.ChooseLibrary, libraries = LibrariesState.Loading) }
      loadLibrariesNow()
    }
  }

  private suspend fun forgetEverything() {
    env.secrets.remove(SecretAccount.DEVICE_KEY)
    env.secrets.remove(SecretAccount.DEVICE_ID)
    env.secrets.remove(SecretAccount.PENDING_SIGN_IN)
    listOf(Stored.SERVER, Stored.SERVER_PIN, Stored.LIBRARY, Stored.LIBRARY_NAME).forEach { env.stored.remove(it) }
    env.settings.forget()
    withContext(env.io) { env.paths.removeAll() }
  }

  // endregion

  // region connect

  fun setAddress(text: String) {
    // A typed address is the system's trust: only the scanned address keeps the key its code carried.
    if (ServerAddress.normalise(text) != scannedServer) serverPin = null
    mutableState.update { it.copy(address = text) }
  }

  fun checkServer() {
    scope.launch { checkServerNow() }
  }

  private suspend fun checkServerNow() {
    val server = ServerAddress.normalise(mutableState.value.address)
    if (server == null) {
      mutableState.update { it.copy(connect = ConnectState.Failed(UiText.Res(R.string.error_enter_address))) }
      return
    }
    mutableState.update { it.copy(connect = ConnectState.Checking) }
    try {
      env.pause()
      val status = env.directory(server, null, serverPin).authStatus(env.newCancel())
      val next =
        if (status.offersSignIn()) {
          ConnectState.Offered(
            status.offerLines(),
          )
        } else {
          failed(status.refusalLine())
        }
      lastOffered = next as? ConnectState.Offered
      mutableState.update { it.copy(server = server, connect = next) }
    } catch (error: PhoneException) {
      mutableState.update { it.copy(connect = failed(error)) }
    }
  }

  /** A scanned QR code names the server (and may name the library): check it at once. */
  fun useScanned(text: String) {
    val payload = ConnectPayload.parse(text)
    if (payload == null) {
      mutableState.update { it.copy(connect = ConnectState.Failed(UiText.Res(R.string.error_not_server_code))) }
      return
    }
    libraryHint = payload.library
    serverPin = payload.pin
    scannedServer = payload.server
    mutableState.update { it.copy(address = payload.server) }
    val pairing = payload.pairing
    if (pairing == null) checkServer() else scope.launch { previewPairingNow(pairing, payload.server) }
  }

  // region approve on the signed-in computer

  private suspend fun previewPairingNow(
    code: String,
    server: String,
  ) {
    mutableState.update { it.copy(connect = ConnectState.Checking) }
    try {
      env.pause()
      val preview = env.directory(server, null, serverPin).pairingPreview(code, env.newCancel())
      pairingCode = code
      libraryHint = preview.project
      mutableState.update {
        it.copy(server = server, connect = ConnectState.Confirm(preview.library, preview.account))
      }
    } catch (error: PhoneException) {
      pairingCode = null
      mutableState.update { it.copy(connect = failed(error)) }
    }
  }

  /** "Join": claim the code under this phone's name and wait for the computer's answer. */
  fun joinPairing() {
    pairingJob = scope.launch { joinPairingNow() }
  }

  private suspend fun joinPairingNow() {
    val now = mutableState.value
    val confirm = now.connect as? ConnectState.Confirm ?: return
    val code = pairingCode ?: return
    mutableState.update { it.copy(connect = ConnectState.AwaitingApproval(confirm.library)) }
    val failure =
      try {
        val directory = env.directory(now.server, null, serverPin)
        adoptKey(PairingPoller(env).collectKey(directory, code), now.server, serverPin)
        null
      } catch (error: PhoneException) {
        failed(error)
      } catch (_: PairingTimedOut) {
        failed(UiText.Res(R.string.error_pairing_expired))
      }
    pairingCode = null
    if (failure != null) mutableState.update { it.copy(connect = failure) }
  }

  /** The person chose not to join (or to stop waiting): back to the empty start. */
  fun cancelPairing() {
    pairingJob?.cancel()
    pairingJob = null
    pairingCode = null
    libraryHint = null
    serverPin = null
    scannedServer = null
    mutableState.update { it.copy(address = "", server = "", connect = ConnectState.Empty) }
  }

  /** "Sign in instead": the browser path, for a person who has no computer to approve on. */
  fun signInInstead() {
    pairingCode = null
    signIn()
  }

  // endregion

  fun signIn() {
    scope.launch { signInNow() }
  }

  private suspend fun signInNow() {
    val server = mutableState.value.server.ifEmpty { return }
    val proof = Pkce.make()
    val request =
      ConnectRequest(
        server = server,
        deviceName = env.device.name,
        challenge = proof.challenge,
        state = Pkce.randomToken(bytes = 16),
        library = libraryHint,
      )
    env.secrets.write(
      SecretAccount.PENDING_SIGN_IN,
      json.encodeToString(PendingSignIn(server, proof.verifier, request.state, libraryHint, serverPin)),
    )
    mutableState.update { it.copy(connect = ConnectState.SigningIn) }
    env.signIn.begin(request)?.let { redirect -> onRedirectNow(redirect) }
  }

  /** The person closed the browser without finishing: back to the ready server. */
  fun cancelSignIn() {
    scope.launch {
      env.secrets.remove(SecretAccount.PENDING_SIGN_IN)
      mutableState.update { it.copy(connect = lastOffered ?: ConnectState.Empty) }
    }
  }

  /** The redirect `io.github.davidamacey.cropwright://connect?code=&state=` reached the app. */
  fun onRedirect(uri: String) {
    scope.launch { onRedirectNow(uri) }
  }

  private suspend fun onRedirectNow(uri: String) {
    val pending = readPending() ?: return
    val result = ConnectResult.parse(uri)
    if (result == null || result.state != pending.state) {
      env.secrets.remove(SecretAccount.PENDING_SIGN_IN)
      mutableState.update { it.copy(connect = ConnectState.Failed(UiText.Res(R.string.error_signin_mismatch))) }
      return
    }
    try {
      env.pause()
      serverPin = pending.pin
      val connector = openCore(library = null, secret = null, server = pending.server)
      val secret = connector.exchangeCode(result.code, pending.verifier, env.newCancel())
      libraryHint = pending.library
      adoptKey(secret, pending.server, pending.pin)
    } catch (error: PhoneException) {
      env.secrets.remove(SecretAccount.PENDING_SIGN_IN)
      mutableState.update { it.copy(connect = failed(error)) }
    }
  }

  /** The device key is in hand, by either way in: keep it with the server, then choose a library. */
  private suspend fun adoptKey(
    secret: String,
    server: String,
    pin: String?,
  ) {
    env.secrets.write(SecretAccount.DEVICE_KEY, secret)
    env.secrets.remove(SecretAccount.PENDING_SIGN_IN)
    env.stored.put(Stored.SERVER, server)
    pin?.let { env.stored.put(Stored.SERVER_PIN, it) } ?: env.stored.remove(Stored.SERVER_PIN)
    withContext(env.io) { env.paths.data(null).deleteRecursively() }
    mutableState.update {
      it.copy(server = server, address = server, phase = Phase.ChooseLibrary, libraries = LibrariesState.Loading)
    }
    loadLibrariesNow()
  }

  private suspend fun readPending(): PendingSignIn? =
    env.secrets.read(SecretAccount.PENDING_SIGN_IN)?.let {
      try {
        json.decodeFromString<PendingSignIn>(it)
      } catch (_: IllegalArgumentException) {
        null
      }
    }

  // endregion

  // region library and registration

  fun loadLibraries() {
    scope.launch { loadLibrariesNow() }
  }

  private suspend fun loadLibrariesNow() {
    val server = mutableState.value.server
    val secret = env.secrets.read(SecretAccount.DEVICE_KEY)
    if (server.isEmpty() || secret == null) {
      mutableState.update { it.copy(phase = Phase.Connect) }
      return
    }
    mutableState.update { it.copy(libraries = LibrariesState.Loading) }
    try {
      env.pause()
      val found = env.directory(server, secret, serverPin).listLibraries(env.newCancel())
      mutableState.update { it.copy(libraries = LibrariesState.Loaded(found)) }
      val hint = libraryHint
      val match = found.firstOrNull { it.slug == hint }
      if (hint != null && match != null) {
        libraryHint = null
        chooseNow(match)
      }
    } catch (error: PhoneException) {
      mutableState.update { it.copy(libraries = LibrariesState.Failed(sentence(error))) }
    }
  }

  fun choose(library: ServerLibrary) {
    scope.launch { chooseNow(library) }
  }

  private suspend fun chooseNow(library: ServerLibrary) {
    if (mutableState.value.signingOut) return
    mutableState.update {
      it.copy(
        librarySlug = library.slug,
        libraryName = library.displayName,
        phase = Phase.Registering,
        registration = RegistrationState.Working,
      )
    }
    registerNow()
  }

  fun register() {
    scope.launch { registerNow() }
  }

  private suspend fun registerNow() {
    val slug = mutableState.value.librarySlug ?: return
    mutableState.update { it.copy(registration = RegistrationState.Working) }
    // Admitted like any report: a sign-out waits for it or ends it.
    env.backups.report { registerIn(slug) }
  }

  private suspend fun registerIn(slug: String) {
    try {
      env.pause()
      val opened = openCore(slug, env.secrets.read(SecretAccount.DEVICE_KEY))
      val cancel = env.newCancel()
      opened.serverConfig(cancel)
      val info = DeviceReport.info(env.device, env.settings.current(), lastBackupAt = null, lastError = null)
      opened.backup().reportDevice(info, cancel)
      core = opened
      env.stored.put(Stored.LIBRARY, slug)
      mutableState.value.libraryName?.let { env.stored.put(Stored.LIBRARY_NAME, it) }
      mutableState.update { it.copy(phase = Phase.Ready, deviceId = deviceId()) }
    } catch (error: PhoneException) {
      mutableState.update { it.copy(registration = RegistrationState.Failed(sentence(error))) }
    }
  }

  /** Back from a failed registration to the list of libraries. */
  fun chooseAnotherLibrary() {
    mutableState.update { it.copy(phase = Phase.ChooseLibrary) }
    loadLibraries()
  }

  // endregion

  // region settings

  /** The switches, as the settings screen shows them. */
  val settings: Flow<DeviceSettingsValues> = env.settings.values

  val appVersion: String get() = env.device.appVersion

  /** Stores a change of the switches; a new picture-cache size reaches the core's cache at once. */
  fun changeSettings(change: (DeviceSettingsValues) -> DeviceSettingsValues) {
    scope.launch {
      val before = env.settings.current()
      env.settings.update(change)
      val after = env.settings.current()
      if (after.cacheGb != before.cacheGb) applyCacheCap(after.capBytes)
    }
  }

  private suspend fun applyCacheCap(cap: ULong) {
    val cache = core?.cache() ?: return
    val issue =
      try {
        withContext(env.io) { cache.setCapBytes(cap) }
        null
      } catch (error: PhoneException) {
        sentence(error)
      }
    mutableState.update { it.copy(cacheIssue = issue) }
  }

  // endregion

  // region sign out

  /**
   * End this phone's key at the server, then forget everything here. A key the server refuses as ended is done;
   * any other failure leaves the person signed in and says why (`force` signs out anyway).
   */
  fun signOut(force: Boolean = false) {
    if (mutableState.value.signingOut) return
    // Said before the first suspension, so a tap that follows finds it.
    mutableState.update { it.copy(signingOut = true, signOutIssue = null) }
    scope.launch {
      try {
        signOutNow(force)
      } finally {
        mutableState.update { it.copy(signingOut = false) }
      }
    }
  }

  private suspend fun signOutNow(force: Boolean) {
    // Runs and reports end first and none starts until the phone is signed out: one that went on would send with the
    // key, write into the folders being removed, or register this phone again.
    env.backups.stopped {
      val now = mutableState.value
      val secret = env.secrets.read(SecretAccount.DEVICE_KEY)
      if (!force && now.server.isNotEmpty() && secret != null) {
        try {
          endKey(now.server, secret, now.librarySlug)
        } catch (error: PhoneException) {
          mutableState.update { it.copy(signOutIssue = sentence(error)) }
          return@stopped
        }
      }
      core?.setCredential(null)
      core = null
      forgetEverything()
      libraryHint = null
      lastOffered = null
      mutableState.value = AppState(phase = Phase.Connect)
    }
  }

  /**
   * Forgetting the phone's device row ends the key with it. With no row, or a forget the server refuses (an
   * archived or read-only library answers before the row), the key is still live and ends itself. A 401 says the
   * server ended it already.
   */
  private suspend fun endKey(
    server: String,
    secret: String,
    slug: String?,
  ) {
    try {
      val directory = env.directory(server, secret, serverPin)
      if (slug != null) {
        try {
          directory.forgetDevice(slug, deviceId(), false, env.newCancel())
          return
        } catch (error: PhoneException.Refused) {
          if (error.status.toInt() == KEY_ENDED) return
        }
      }
      directory.revokeOwnKey(env.newCancel())
    } catch (error: PhoneException.Refused) {
      if (error.status.toInt() != KEY_ENDED) throw error
    }
  }

  /**
   * Settings, Change library: one library at a time, because the core is bound to one. The sign-in and this
   * phone's pairing stay; the old library forgets this phone, its queue and files here are cleared (what it already
   * holds stays there), and the person picks another. A server that cannot be reached changes nothing and says why.
   */
  fun changeLibrary() {
    scope.launch { changeLibraryNow() }
  }

  private suspend fun changeLibraryNow() {
    val now = mutableState.value
    val secret = env.secrets.read(SecretAccount.DEVICE_KEY)
    val slug = now.librarySlug
    if (now.server.isEmpty() || slug == null || secret == null) return
    // Runs and reports end first and none starts until the phone has left: one that went on would register this
    // phone in the old library again.
    val left = env.backups.stopped { leaveLibrary(now.server, secret, slug) }
    if (!left) return
    mutableState.update {
      it.copy(
        phase = Phase.ChooseLibrary,
        librarySlug = null,
        libraryName = null,
        libraries = LibrariesState.Loading,
        changeLibraryIssue = null,
      )
    }
    loadLibrariesNow()
  }

  /**
   * The old library forgets this phone (its key stays), then what is here of it goes. A library being deleted
   * refuses the forget (409); its rows go with it, so the phone still leaves. False: nothing changed.
   */
  private suspend fun leaveLibrary(
    server: String,
    secret: String,
    slug: String,
  ): Boolean {
    try {
      env.directory(server, secret, serverPin).forgetDevice(slug, deviceId(), true, env.newCancel())
    } catch (error: PhoneException.Refused) {
      if (error.status.toInt() !in LEAVABLE_STATUSES) {
        mutableState.update { it.copy(changeLibraryIssue = sentence(error)) }
        return false
      }
    } catch (error: PhoneException) {
      mutableState.update { it.copy(changeLibraryIssue = sentence(error)) }
      return false
    }
    core = null
    withContext(env.io) {
      env.paths.data(slug).deleteRecursively()
      env.paths.cache(slug).deleteRecursively()
    }
    env.stored.remove(Stored.LIBRARY)
    env.stored.remove(Stored.LIBRARY_NAME)
    // A "Back up now" still waiting for its network would otherwise run in the next library.
    env.cancelQueuedBackups()
    return true
  }

  fun dismissChangeLibraryIssue() {
    mutableState.update { it.copy(changeLibraryIssue = null) }
  }

  fun dismissSignOutIssue() {
    mutableState.update { it.copy(signOutIssue = null) }
  }

  // endregion

  private suspend fun openCore(
    library: String?,
    secret: String?,
    server: String = mutableState.value.server,
  ): CoreInterface {
    val config =
      CoreConfig(
        dataDir = env.paths.data(library).path,
        cacheDir = env.paths.cache(library).path,
        serverUrl = server,
        library = library.orEmpty(),
        deviceId = deviceId(),
        credential = secret,
        cacheCapBytes = env.settings.current().capBytes,
        serverPin = serverPin,
      )
    return withContext(env.io) { env.openCore(config) }
  }

  private fun failed(sentence: UiText) = ConnectState.Failed(sentence)

  private fun failed(error: PhoneException) = ConnectState.Failed(sentence(error))

  private object Stored {
    const val SERVER = "server_url"
    const val SERVER_PIN = "server_pin"
    const val LIBRARY = "library_slug"
    const val LIBRARY_NAME = "library_name"
  }

  companion object {
    private const val KEY_ENDED = 401
    private const val NO_DEVICE_ROW = 404
    private const val LIBRARY_CLOSED = 409
    private val LEAVABLE_STATUSES = setOf(KEY_ENDED, NO_DEVICE_ROW, LIBRARY_CLOSED)

    /** The sentence to show for a failure: the server's own for a refusal, the core's for the rest. */
    fun sentence(error: PhoneException): UiText =
      when (error) {
        is PhoneException.Offline -> UiText.Served(error.detail)
        is PhoneException.Refused -> UiText.Served(error.detail)
        is PhoneException.Server -> UiText.Res(R.string.error_server_failed, listOf(error.status.toInt()))
        is PhoneException.Cancelled -> UiText.Res(R.string.cancelled)
        is PhoneException.Failed -> UiText.Served(error.detail)
        is PhoneException.Gone -> UiText.Res(R.string.error_photo_gone)
      }

    /** Whether a person can sign in here now. */
    fun AuthStatus.offersSignIn(): Boolean = !setupRequired && (methods.isEmpty() || methods.any { it.offered })

    /** The served names of the methods on offer, and the served reasons of those that are not. */
    fun AuthStatus.offerLines(): List<String> =
      methods.map { method ->
        if (!method.offered && method.reason != null) "${method.label}: ${method.reason}" else method.label
      }

    /** What to tell the person when the server offers no sign-in. */
    fun AuthStatus.refusalLine(): UiText {
      val text = if (setupRequired) setupMessage.orEmpty() else offerLines().joinToString("\n")
      return if (text.isEmpty()) UiText.Res(R.string.error_no_sign_in) else UiText.Served(text)
    }
  }
}
