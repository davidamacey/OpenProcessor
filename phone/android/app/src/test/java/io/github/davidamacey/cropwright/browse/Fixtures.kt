package io.github.davidamacey.cropwright.browse

import io.github.davidamacey.cropwright.core.Album
import io.github.davidamacey.cropwright.core.CoverBox
import io.github.davidamacey.cropwright.core.MediaKind
import io.github.davidamacey.cropwright.core.MonthCount
import io.github.davidamacey.cropwright.core.Photo
import io.github.davidamacey.cropwright.core.PhotoHdr
import io.github.davidamacey.cropwright.core.PhotoInfo
import io.github.davidamacey.cropwright.core.PhotoMedia
import io.github.davidamacey.cropwright.core.PhotoPage
import io.github.davidamacey.cropwright.support.UiText

fun photo(
  id: String,
  hdr: PhotoHdr? = null,
  favourite: Boolean = false,
  takenLocal: String? = "2026-11-02T10:00:00",
  media: PhotoMedia = PhotoMedia.PHOTO,
) = Photo(
  imageId = id,
  aspect = 1.5,
  thumbhash = null,
  takenLocal = takenLocal,
  takenUtc = null,
  favourite = favourite,
  inTimeline = true,
  media = media,
  durationS = if (media == PhotoMedia.VIDEO) 12.0 else null,
  stackId = null,
  stackPick = null,
  badges = emptyList(),
  alt = "Photo $id",
  updated = "2026-11-02T10:00:00Z",
  hdrKind = hdr,
  contentEtag = null,
)

fun photoInfo(
  id: String,
  redact: List<CoverBox> = emptyList(),
  redactPending: Boolean = false,
) = PhotoInfo(
  imageId = id,
  fileName = "$id.jpg",
  fileSizeBytes = 1_000uL,
  fileFormat = "JPEG",
  width = 4u,
  height = 3u,
  mediaKind = MediaKind.PHOTO,
  panorama = null,
  motionNote = null,
  hdrKind = null,
  hdrLabel = null,
  title = null,
  caption = null,
  keywords = emptyList(),
  takenLocal = null,
  takenUtc = null,
  offsetMinutes = null,
  cameraMake = null,
  cameraModel = null,
  lensModel = null,
  focalLengthMm = null,
  focalLength35mm = null,
  placeLabel = null,
  albums = emptyList(),
  people = emptyList(),
  objects = emptyList(),
  files = emptyList(),
  textOcr = null,
  favourite = false,
  phoneHints = emptyList(),
  redact = redact,
  redactPending = redactPending,
  facesHidden = false,
)

fun album(
  id: String,
  name: String = "Album $id",
  count: Long = 1,
) = Album(
  albumId = id,
  name = name,
  coverImageId = null,
  count = count,
  sort = "position",
  updated = "2026-11-02T10:00:00Z",
)

fun month(
  month: String,
  count: Int,
) = MonthCount(month = month, count = count.toULong())

fun page(
  vararg ids: String,
  next: String? = null,
) = PhotoPage(photos = ids.map { photo(it) }, next = next)

/** A session that answers from a script: what the next sync does, and the counter the model watches. */
class FakeSession(
  override val changes: kotlinx.coroutines.flow.MutableStateFlow<ULong> =
    kotlinx.coroutines.flow.MutableStateFlow(0uL),
) : BrowseSession {
  var syncResult: SyncResult = SyncResult.Synced
  var syncs = 0
  var onSync: () -> Unit = {}

  override suspend fun sync(): SyncResult {
    syncs += 1
    onSync()
    return syncResult
  }
}

fun served(text: String) = UiText.Served(text)
