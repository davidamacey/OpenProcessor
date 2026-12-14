package io.github.davidamacey.cropwright.browse

import android.content.pm.ActivityInfo
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import androidx.activity.ComponentActivity
import androidx.compose.ui.test.junit4.v2.createAndroidComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import io.github.davidamacey.cropwright.core.Album
import io.github.davidamacey.cropwright.core.AlbumPage
import io.github.davidamacey.cropwright.core.BrowseInterface
import io.github.davidamacey.cropwright.core.CacheInterface
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.CellCover
import io.github.davidamacey.cropwright.core.CoverBox
import io.github.davidamacey.cropwright.core.CoverKind
import io.github.davidamacey.cropwright.core.CoverStyle
import io.github.davidamacey.cropwright.core.MediaKind
import io.github.davidamacey.cropwright.core.MediaPart
import io.github.davidamacey.cropwright.core.MediaRequest
import io.github.davidamacey.cropwright.core.MonthCount
import io.github.davidamacey.cropwright.core.OriginalFile
import io.github.davidamacey.cropwright.core.Photo
import io.github.davidamacey.cropwright.core.PhotoHdr
import io.github.davidamacey.cropwright.core.PhotoInfo
import io.github.davidamacey.cropwright.core.PhotoMedia
import io.github.davidamacey.cropwright.core.PhotoPage
import io.github.davidamacey.cropwright.core.PictureKind
import io.github.davidamacey.cropwright.core.StoreObserver
import io.github.davidamacey.cropwright.core.TransferListener
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

/**
 * The viewer on an emulator with a hand-made core: an HDR photo puts the window in HDR colour mode and an SDR one
 * does not, and a photo the store drops leaves the open viewer. Pending first Mac run (O4); the colour mode is the
 * window's setting, so whether a display shows the headroom is a check on a real HDR phone.
 */
@RunWith(AndroidJUnit4::class)
class ViewerTest {
  @get:Rule
  val compose = createAndroidComposeRule<ComponentActivity>()

  private val folder = InstrumentationRegistry.getInstrumentation().targetContext.cacheDir

  private fun picture(): File =
    File(folder, "viewer-test.png").also { file ->
      file.outputStream().use {
        Bitmap.createBitmap(8, 8, Bitmap.Config.ARGB_8888).compress(Bitmap.CompressFormat.PNG, 100, it)
      }
    }

  private fun photoRow(
    id: String,
    hdr: PhotoHdr,
  ) = Photo(
    imageId = id,
    aspect = 1.0,
    thumbhash = null,
    takenLocal = null,
    takenUtc = null,
    favourite = false,
    inTimeline = true,
    media = PhotoMedia.PHOTO,
    durationS = null,
    stackId = null,
    stackPick = null,
    badges = emptyList(),
    alt = "Photo $id",
    updated = "2026-12-01T00:00:00Z",
    hdrKind = hdr,
    contentEtag = null,
  )

  private fun photoInfo(
    id: String,
    redact: List<CoverBox>,
    redactPending: Boolean,
  ) = PhotoInfo(
    imageId = id,
    fileName = "$id.png",
    fileSizeBytes = 1uL,
    fileFormat = "PNG",
    width = 8u,
    height = 8u,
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

  /** A core whose store holds [held] and whose original is the picture above. */
  private inner class HandMadeBrowse(
    val held: MutableMap<String, Photo>,
    private val redact: List<CoverBox> = emptyList(),
    private val redactPending: Boolean = false,
  ) : BrowseInterface {
    val file = picture()

    override fun photo(imageId: String): Photo? = held[imageId]

    override suspend fun original(
      imageId: String,
      part: MediaPart,
      listener: TransferListener?,
      cancel: CancelToken,
    ) = OriginalFile(path = file.path, sizeBytes = file.length().toULong(), contentType = "image/png")

    override fun album(albumId: String): Album? = null

    override fun albumPage(
      albumId: String,
      after: String?,
      limit: UInt,
    ) = PhotoPage(emptyList(), null)

    override fun albumsPage(
      after: String?,
      limit: UInt,
    ) = AlbumPage(emptyList(), null)

    override suspend fun covers(
      imageIds: List<String>,
      cancel: CancelToken,
    ): List<CellCover> = error("the grids are not shown here")

    override suspend fun detail(
      imageId: String,
      cancel: CancelToken,
    ): PhotoInfo = photoInfo(imageId, redact, redactPending)

    override fun favouritesPage(
      after: String?,
      limit: UInt,
    ) = PhotoPage(emptyList(), null)

    override fun mediaRequest(
      imageId: String,
      part: MediaPart,
    ): MediaRequest = error("no player here")

    override fun months(): List<MonthCount> = emptyList()

    override suspend fun setFavourite(
      imageId: String,
      favourite: Boolean,
      cancel: CancelToken,
    ): Photo = error("not used")

    override fun setObserver(observer: StoreObserver?) = Unit

    override fun timelinePage(
      month: String,
      after: String?,
      limit: UInt,
    ) = PhotoPage(emptyList(), null)

    override fun version(): ULong = 0uL
  }

  private class HandMadeCache(
    private val file: File,
  ) : CacheInterface {
    override fun capBytes(): ULong = 0uL

    override fun clear() = Unit

    override suspend fun picture(
      imageId: String,
      kind: PictureKind,
      cancel: CancelToken,
    ) = file.path

    override fun setCapBytes(cap: ULong) = Unit

    override fun usedBytes(): ULong = 0uL
  }

  private class Changes : BrowseSession {
    override val changes: MutableStateFlow<ULong> = MutableStateFlow(0uL)

    override suspend fun sync(): SyncResult = SyncResult.Synced
  }

  private fun show(
    browse: HandMadeBrowse,
    photo: Photo,
    session: BrowseSession = Changes(),
    onClose: () -> Unit = {},
  ) {
    val loader =
      ImageLoader<Bitmap>(
        browse = browse,
        cache = HandMadeCache(browse.file),
        newCancel = { CancelToken() },
        io = Dispatchers.IO,
        decode = { path, _ -> BitmapFactory.decodeFile(path) },
        weigh = { it.allocationByteCount },
        maxBytes = MEMORY_BYTES,
        placeholder = { null },
      )
    val pages = PagedList({ _, _ -> listOf(photo) to null }, Dispatchers.IO)
    runBlocking { pages.ensure(0) }
    val model =
      ViewerModel(browse, session, {
        true
      }, { CancelToken() }, kotlinx.coroutines.CoroutineScope(Dispatchers.Main.immediate), Dispatchers.IO)
    compose.setContent {
      Viewer(model, { PhotoSequence(listOf(pages)) }, start = 0, loader = loader, onClose = onClose)
    }
  }

  private fun colourMode() = compose.activity.window.colorMode

  @Test
  fun anHdrOriginalPutsTheWindowInHdrColourMode() {
    val hdr = photoRow("hdr", PhotoHdr.GAIN_MAP)
    show(HandMadeBrowse(mutableMapOf(hdr.imageId to hdr)), hdr)
    compose.waitUntil(WAIT_MS) { colourMode() == ActivityInfo.COLOR_MODE_HDR }
    assertEquals(ActivityInfo.COLOR_MODE_HDR, colourMode())
  }

  @Test
  fun anSdrOriginalLeavesTheWindowInItsDefaultColourMode() {
    val sdr = photoRow("sdr", PhotoHdr.SDR)
    show(HandMadeBrowse(mutableMapOf(sdr.imageId to sdr)), sdr)
    compose.waitUntil(WAIT_MS) { compose.onAllNodesWithTagCount("viewer.original") > 0 }
    compose.onNodeWithTag("viewer.original").performClick()
    compose.waitUntil(WAIT_MS) { compose.onAllNodesWithTagCount("viewer.original.shown") > 0 }
    assertEquals(ActivityInfo.COLOR_MODE_DEFAULT, colourMode())
  }

  @Test
  fun aPhotoTheStoreDropsLeavesTheOpenViewer() {
    val row = photoRow("a", PhotoHdr.SDR)
    val browse = HandMadeBrowse(mutableMapOf(row.imageId to row))
    val session = Changes()
    var closed = false
    show(browse, row, session) { closed = true }
    compose.waitUntil(WAIT_MS) { compose.onAllNodesWithTagCount("viewer") > 0 }
    browse.held.clear()
    session.changes.value = 1uL
    compose.waitUntil(WAIT_MS) { closed }
    assertTrue(closed)
  }

  @Test
  fun aPhotoWhoseAnalysisHasNotSettledShowsAPlaceholderAndNeverItsPicture() {
    val row = photoRow("a", PhotoHdr.SDR)
    show(HandMadeBrowse(mutableMapOf(row.imageId to row), redactPending = true), row)
    compose.waitUntil(WAIT_MS) { compose.onAllNodesWithTagCount("viewer.original") > 0 }
    compose.onNodeWithTag("viewer.original").performClick()
    compose.waitUntil(WAIT_MS) { compose.onAllNodesWithTagCount("viewer.original.shown") > 0 }
    assertEquals(1, compose.onAllNodesWithTagCount("viewer.covered"))
    assertEquals(0, compose.onAllNodesWithTagCount("viewer.original.image"))
  }

  @Test
  fun aServedBoxIsDrawnOverTheOriginal() {
    val row = photoRow("a", PhotoHdr.SDR)
    val face = CoverBox(CoverKind.FACE, CoverStyle.COVER, 0.1, 0.1, 0.4, 0.4)
    show(HandMadeBrowse(mutableMapOf(row.imageId to row), redact = listOf(face)), row)
    compose.waitUntil(WAIT_MS) { compose.onAllNodesWithTagCount("viewer.cover.box") > 0 }
    assertEquals(1, compose.onAllNodesWithTagCount("viewer.cover.box"))
  }

  private fun androidx.compose.ui.test.junit4.ComposeTestRule.onAllNodesWithTagCount(tag: String): Int =
    onAllNodes(
      androidx.compose.ui.test
        .hasTestTag(tag),
    ).fetchSemanticsNodes().size

  private companion object {
    const val WAIT_MS = 20_000L
    const val MEMORY_BYTES = 16_000_000
  }
}
