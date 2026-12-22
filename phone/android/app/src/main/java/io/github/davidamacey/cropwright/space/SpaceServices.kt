package io.github.davidamacey.cropwright.space

import android.content.Context
import androidx.datastore.preferences.preferencesDataStore
import io.github.davidamacey.cropwright.backup.BackupServices
import io.github.davidamacey.cropwright.backup.MediaStoreLibrary
import io.github.davidamacey.cropwright.backup.MediaStoreOpener
import io.github.davidamacey.cropwright.backup.ResourceReader
import io.github.davidamacey.cropwright.core.CoreInterface
import io.github.davidamacey.cropwright.ui.root.AppEnvironment
import java.io.File
import kotlinx.coroutines.CoroutineScope

// One DataStore per file for the whole process.
private val Context.spaceStore by preferencesDataStore(name = "space")

/** Builds the space and deleting models from what the app already holds. */
object SpaceServices {
  fun store(context: Context) = SpaceStore(context.spaceStore)

  private fun phone(
    context: Context,
    env: AppEnvironment,
    core: CoreInterface,
    library: String,
    confirm: SystemConfirm,
  ): Pair<PhoneAssets, PhoneDeleter> {
    val media = MediaStoreLibrary(context)
    val reader =
      ResourceReader(
        media,
        MediaStoreOpener(context.contentResolver),
        File(env.paths.cache(library), "exports"),
        env.io,
      )
    val assets = MediaStoreAssets(media, reader, env.io)
    val deleter = MediaStoreDeleter(MediaStoreTrash(context.contentResolver), confirm, env.io)
    return assets to PhoneDeleter(core.backup(), assets, deleter, env.newCancel, env.io)
  }

  fun space(
    context: Context,
    env: AppEnvironment,
    core: CoreInterface,
    library: String,
    confirm: SystemConfirm,
    scope: CoroutineScope,
  ): SpaceModel {
    val (assets, deleter) = phone(context, env, core, library, confirm)
    return SpaceModel(
      core = core.backup(),
      assets = assets,
      phone = deleter,
      store = store(context),
      settings = { env.settings.current() },
      access = { BackupServices.access(context) },
      newCancel = env.newCancel,
      clock = System::currentTimeMillis,
      scope = scope,
      io = env.io,
    )
  }

  fun deleteSync(
    context: Context,
    env: AppEnvironment,
    core: CoreInterface,
    library: String,
    confirm: SystemConfirm,
    scope: CoroutineScope,
  ): DeleteSyncModel {
    val (_, deleter) = phone(context, env, core, library, confirm)
    return DeleteSyncModel(
      core = core.backup(),
      phone = deleter,
      settings = { env.settings.current() },
      setSwitch = { change -> env.settings.update(change) },
      access = { BackupServices.access(context) },
      newCancel = env.newCancel,
      clock = System::currentTimeMillis,
      scope = scope,
      io = env.io,
    )
  }
}
