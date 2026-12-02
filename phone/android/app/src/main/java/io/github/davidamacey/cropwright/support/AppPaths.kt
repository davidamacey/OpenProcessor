package io.github.davidamacey.cropwright.support

import android.content.Context
import java.io.File

/**
 * The app's folders: the core's database lives in the private files folder, the picture cache in the cache folder
 * (the system may clear it). `library` is the slug, or `null` for the short-lived core that trades the connect code.
 */
interface AppPaths {
  fun data(library: String?): File

  fun cache(library: String?): File

  fun removeAll()
}

class ContextPaths(
  context: Context,
) : AppPaths {
  private val support = File(context.filesDir, "cropwright")
  private val caches = File(context.cacheDir, "cropwright")

  override fun data(library: String?) = File(support, library ?: "connect")

  override fun cache(library: String?) = File(caches, library ?: "connect")

  override fun removeAll() {
    support.deleteRecursively()
    caches.deleteRecursively()
  }
}

/** The facts of this phone the device report carries. */
data class DeviceFacts(
  val name: String,
  val osVersion: String,
  val appVersion: String,
)
