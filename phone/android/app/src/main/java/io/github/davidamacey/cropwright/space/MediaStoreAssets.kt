package io.github.davidamacey.cropwright.space

import io.github.davidamacey.cropwright.backup.AssetRef
import io.github.davidamacey.cropwright.backup.MediaItem
import io.github.davidamacey.cropwright.backup.MediaKind
import io.github.davidamacey.cropwright.backup.MediaLibrary
import io.github.davidamacey.cropwright.backup.ResourceReader
import kotlin.coroutines.coroutineContext
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext

/** The phone's media store as [PhoneAssets]: finding items is [ResourceReader]'s, listing a folder is here. */
class MediaStoreAssets(
  private val library: MediaLibrary,
  private val reader: ResourceReader,
  private val io: CoroutineDispatcher,
) : PhoneAssets {
  override suspend fun resolve(refs: Set<String>): Map<String, MediaItem> = reader.resolve(refs)

  override suspend fun refsIn(folders: Set<String>): Set<String> =
    withContext(io) {
      val found = HashSet<String>()
      for (volume in library.volumes()) {
        for (kind in MediaKind.entries) {
          library.items(volume, kind, null).use { rows ->
            while (true) {
              coroutineContext.ensureActive()
              val chunk = rows.next(CHUNK)
              if (chunk.isEmpty()) break
              chunk.filter { it.relativePath in folders }.mapTo(found) { AssetRef.of(it) }
            }
          }
        }
      }
      found
    }

  private companion object {
    const val CHUNK = 1000
  }
}
