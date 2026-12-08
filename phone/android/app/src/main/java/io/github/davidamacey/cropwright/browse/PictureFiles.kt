package io.github.davidamacey.cropwright.browse

import io.github.davidamacey.cropwright.core.BrowseInterface
import io.github.davidamacey.cropwright.core.CacheInterface
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.PictureKind
import io.github.davidamacey.cropwright.core.SharedAlbumsInterface

/** Where an [ImageLoader] gets a picture's file: the person's own library, or one share of another person's. */
interface PictureFiles {
  /** Whether the photo may still be asked for: the store (or the share) still holds it. */
  fun holds(imageId: String): Boolean

  /** The picture's file, cached or fetched through the core. */
  suspend fun file(
    imageId: String,
    kind: PictureKind,
  ): String
}

/** The person's own photos: held while the store has the row, fetched through the phone media routes. */
class LibraryPictureFiles(
  private val browse: BrowseInterface,
  private val cache: CacheInterface,
  private val newCancel: () -> CancelToken,
) : PictureFiles {
  override fun holds(imageId: String) = browse.photo(imageId) != null

  override suspend fun file(
    imageId: String,
    kind: PictureKind,
  ): String = withCancelToken(newCancel) { cache.picture(imageId, kind, it) }
}

/**
 * The photos of one share of albums other people share: fetched through the share's own route, never through the
 * person's library. The core refuses a photo the owner withdrew with the served sentence.
 */
class SharedPictureFiles(
  private val shared: SharedAlbumsInterface,
  private val shareId: String,
  private val newCancel: () -> CancelToken,
) : PictureFiles {
  override fun holds(imageId: String) = true

  override suspend fun file(
    imageId: String,
    kind: PictureKind,
  ): String = withCancelToken(newCancel) { shared.picture(shareId, imageId, kind, it) }
}
