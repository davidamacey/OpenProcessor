package io.github.davidamacey.cropwright.backup

import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import androidx.core.content.ContextCompat
import androidx.datastore.preferences.preferencesDataStore
import io.github.davidamacey.cropwright.CropwrightApp
import io.github.davidamacey.cropwright.core.CoreConfig
import io.github.davidamacey.cropwright.core.CoreInterface
import io.github.davidamacey.cropwright.status.StatusServices
import io.github.davidamacey.cropwright.support.SecretAccount
import io.github.davidamacey.cropwright.ui.root.AppEnvironment
import java.io.File
import java.time.Instant
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.withContext

// One DataStore per file for the whole process (the delegate is the documented way to hold that rule).
private val Context.backupStore by preferencesDataStore(name = "backup")

/**
 * Builds the backup run from what the app already holds. The periodic worker has no screen to hand it the core,
 * so it opens the core of the stored library itself; the Backup screen passes the one it has.
 */
object BackupServices {
  // The keys AppModel stores the connection under (its private `Stored`).
  private const val SERVER = "server_url"
  private const val SERVER_PIN = "server_pin"
  private const val LIBRARY = "library_slug"

  fun folders(context: Context) = BackupFolders(context.backupStore)

  /** The run for a worker or job: opens the stored library's core, or `null` when this phone is not signed in. */
  suspend fun session(app: CropwrightApp): BackupSession? {
    val env = app.live.environment
    val library = env.stored.get(LIBRARY) ?: return null
    val server = env.stored.get(SERVER) ?: return null
    val key = env.secrets.read(SecretAccount.DEVICE_KEY) ?: return null
    val deviceId = env.secrets.read(SecretAccount.DEVICE_ID) ?: return null
    val config =
      CoreConfig(
        dataDir = env.paths.data(library).path,
        cacheDir = env.paths.cache(library).path,
        serverUrl = server,
        library = library,
        deviceId = deviceId,
        credential = key,
        cacheCapBytes = env.settings.current().capBytes,
        serverPin = env.stored.get(SERVER_PIN),
      )
    val core = withContext(env.io) { env.openCore(config) }
    return build(app, env, core, library)
  }

  /** The run and what it records, over a core that is already open (the Backup screen's own). */
  fun build(
    context: Context,
    env: AppEnvironment,
    core: CoreInterface,
    library: String,
  ): BackupSession {
    val media = MediaStoreLibrary(context)
    val backup = core.backup()
    val controller =
      BackupController(
        core = backup,
        scanner =
          MediaScanner(
            media,
            Generations(File(env.paths.data(library), "scan/generations.json")),
            backup,
            env.io,
          ),
        reader =
          ResourceReader(
            media,
            MediaStoreOpener(context.contentResolver),
            File(env.paths.cache(library), "exports"),
            env.io,
          ),
        access = { access(context) },
        folders = { folders(context).current() },
        network = { UploadNetwork.of(env.settings.current()) },
        probe = ConnectivityProbe(context),
        newCancel = env.newCancel,
        clock = { System.currentTimeMillis() / MILLIS },
        io = env.io,
        device = env.device,
        settings = { env.settings.current() },
        backlog = DescribeBacklog(File(env.paths.data(library), "scan/describe_backlog.json")),
        onReported = { status -> StatusServices.store(context).record(System.currentTimeMillis(), status.stateLabel) },
        reporting = { send -> env.backups.report(send) },
      )
    return BackupSession(controller, RunLog(File(env.paths.data(library), "run_log.json"))) { access(context) }
  }

  /** What the Backup screen shows, over the core the app has open. */
  fun model(
    context: Context,
    env: AppEnvironment,
    core: CoreInterface,
    library: String,
    scope: CoroutineScope,
  ) = BackupModel(
    core = core.backup(),
    folders = folders(context),
    library = MediaStoreLibrary(context),
    runLog = RunLog(File(env.paths.data(library), "run_log.json")),
    access = { access(context) },
    running = BackupNow.running(context),
    ended = env.backups.ended,
    start = { BackupNow.start(context, UploadNetwork.of(env.settings.current())) },
    resolve = { refs ->
      ResourceReader(
        MediaStoreLibrary(context),
        MediaStoreOpener(context.contentResolver),
        File(env.paths.cache(library), "exports"),
        env.io,
      ).resolve(refs)
    },
    pause = WorkPauseControl(context, env.settings),
    networkChanges = ConnectivityProbe(context).changes,
    settings = { env.settings.current() },
    scope = scope,
    io = env.io,
    extras = { StatusServices.card(context) },
  )

  /** Pause backup from Settings: the same switch and work as the Backup tab's button; Resume starts a run. */
  suspend fun setPaused(
    context: Context,
    paused: Boolean,
  ) {
    val env = (context.applicationContext as CropwrightApp).live.environment
    val control = WorkPauseControl(context, env.settings)
    if (paused) {
      control.pause()
    } else {
      control.resume()
      BackupNow.start(context, UploadNetwork.of(env.settings.current()))
    }
  }

  /** The access, asked of the system now (never kept). */
  fun access(context: Context): BackupAccess =
    MediaPermissions.access(Build.VERSION.SDK_INT) {
      ContextCompat.checkSelfPermission(context, it) == PackageManager.PERMISSION_GRANTED
    }

  private const val MILLIS = 1000L
}

/** A run and the log it is counted in. */
class BackupSession(
  val controller: BackupController,
  val log: RunLog,
  val access: () -> BackupAccess,
)

/** One run for either trigger, counted in the log. */
object BackupRuns {
  /** `null` when this phone is not signed in, or is leaving its library. */
  suspend fun run(
    app: CropwrightApp,
    trigger: Trigger,
    onProgress: (RunProgress) -> Unit = {},
  ): RunReport? {
    val gate = app.live.environment.backups
    return gate.run { runStored(app, trigger, onProgress) }
  }

  private suspend fun runStored(
    app: CropwrightApp,
    trigger: Trigger,
    onProgress: (RunProgress) -> Unit,
  ): RunReport? {
    val session = BackupServices.session(app) ?: return null
    val report = session.controller.run(onProgress)
    // A paused app did not run: it is neither a run of the log nor a "last backup".
    if (report.paused) return report
    session.log.record(trigger, session.access(), report, Instant.now().toString())
    report.recheckAfterS?.let { SettleWork.start(app, it) }
    return report
  }

  /** Whether the look is to be repeated: the server still works on files, or did not answer. */
  suspend fun settle(app: CropwrightApp): Boolean {
    val gate = app.live.environment.backups
    val report = gate.run { settleStored(app) } ?: return false
    return report.offline || report.recheckAfterS != null
  }

  private suspend fun settleStored(app: CropwrightApp): RunReport? {
    val session = BackupServices.session(app) ?: return null
    return session.controller.settle(session.log.read().lastError)
  }
}
