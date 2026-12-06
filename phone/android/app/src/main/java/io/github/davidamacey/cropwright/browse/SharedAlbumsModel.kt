package io.github.davidamacey.cropwright.browse

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.core.SharedAlbum
import io.github.davidamacey.cropwright.core.SharedAlbumsInterface
import io.github.davidamacey.cropwright.core.SharedPhoto
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.withContext

/** An album of another library is named by its share too: one album id belongs to one library. */
val SharedAlbum.rowId: String get() = "$shareId/$albumId"

/** The photos of one shared album, in the album's own order, and whether the store still holds the album. */
class SharedAlbumModel(
  private val hub: BrowseHub,
  private val shared: SharedAlbumsInterface,
  val album: SharedAlbum,
  scope: CoroutineScope,
) : BrowseModel(hub, scope) {
  var photos: PagedList<SharedPhoto> by mutableStateOf(PagedList({ _, _ -> emptyList<SharedPhoto>() to null }, hub.io))
    private set

  /** The owner stopped sharing the album: the screen leaves. A read that fails is not taken as "gone". */
  var gone: Boolean by mutableStateOf(false)
    private set

  override suspend fun load(): Int {
    val held =
      try {
        withContext(hub.io) { shared.album(album.shareId, album.albumId) != null }
      } catch (_: PhoneException) {
        true
      }
    if (!held) {
      gone = true
      return 0
    }
    val fresh =
      PagedList(
        { after, limit ->
          shared.albumPage(album.shareId, album.albumId, after, limit).let { it.photos to it.next }
        },
        hub.io,
      )
    fresh.ensure(0)
    photos = fresh
    return fresh.size
  }
}
