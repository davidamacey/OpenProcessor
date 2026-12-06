package io.github.davidamacey.cropwright

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import com.android.tools.screenshot.PreviewTest
import io.github.davidamacey.cropwright.browse.AlbumsContent
import io.github.davidamacey.cropwright.browse.BrowseState
import io.github.davidamacey.cropwright.browse.EmptyText
import io.github.davidamacey.cropwright.browse.GridContent
import io.github.davidamacey.cropwright.browse.GridSection
import io.github.davidamacey.cropwright.browse.InfoBody
import io.github.davidamacey.cropwright.browse.InfoState
import io.github.davidamacey.cropwright.browse.OriginalState
import io.github.davidamacey.cropwright.browse.PagedList
import io.github.davidamacey.cropwright.browse.ViewerChrome
import io.github.davidamacey.cropwright.browse.ViewerState
import io.github.davidamacey.cropwright.core.Album
import io.github.davidamacey.cropwright.core.AlbumRef
import io.github.davidamacey.cropwright.core.MediaKind
import io.github.davidamacey.cropwright.core.Photo
import io.github.davidamacey.cropwright.core.PhotoHdr
import io.github.davidamacey.cropwright.core.PhotoInfo
import io.github.davidamacey.cropwright.core.PhotoMedia
import io.github.davidamacey.cropwright.support.UiText
import io.github.davidamacey.cropwright.ui.theme.CropwrightTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking

private const val OFFLINE = "The server cannot be reached: the connection was refused."
private val TIMELINE_EMPTY = EmptyText(R.string.timeline_empty_title, R.string.timeline_empty_help)

private fun photo(
    n: Int,
    hdr: PhotoHdr? = null,
    video: Boolean = false,
) = Photo(
    imageId = "p$n",
    aspect = 1.0,
    thumbhash = null,
    takenLocal = "2026-11-02T10:00:00",
    takenUtc = null,
    favourite = n % 5 == 0,
    inTimeline = true,
    media = if (video) PhotoMedia.VIDEO else PhotoMedia.PHOTO,
    durationS = if (video) 12.0 else null,
    stackId = null,
    stackPick = null,
    badges = emptyList(),
    alt = "Photo $n",
    updated = "2026-11-02T10:00:00Z",
    hdrKind = hdr,
    contentEtag = null,
)

private fun section(
    key: String,
    title: String,
    from: Int,
    count: Int,
    offset: Int,
): GridSection {
    val pages = PagedList({ _, _ -> List(count) { photo(from + it, video = (from + it) % 7 == 0) } to null }, Dispatchers.Unconfined, count)
    runBlocking { pages.ensure(count - 1) }
    return GridSection(key, UiText.Served(title), pages, offset)
}

/** A square of flat colour where a photo would be: the screenshots show the layout, not the pictures. */
@Composable
private fun FlatTile(photo: Photo?) {
    val shade = ((photo?.imageId?.drop(1)?.toIntOrNull() ?: 0) * 37) % 100 / 100f
    Box(Modifier.aspectRatio(1f).background(Color(0.2f + shade * 0.4f, 0.3f, 0.5f - shade * 0.2f)))
}

@Composable
private fun Timeline(
    state: BrowseState,
    banner: UiText? = null,
    sections: List<GridSection> = emptyList(),
) {
    CropwrightTheme {
        GridContent(
            title = "Photos",
            state = state,
            banner = banner,
            refreshing = false,
            empty = TIMELINE_EMPTY,
            sections = sections,
            onRefresh = {},
            onOpen = {},
            tile = { photo, _ -> FlatTile(photo) },
        )
    }
}

@PreviewTest
@ScreenMatrix
@Composable
fun TimelineLoading() = Timeline(BrowseState.Loading)

@PreviewTest
@ScreenMatrix
@Composable
fun TimelineEmpty() = Timeline(BrowseState.Empty)

@PreviewTest
@ScreenMatrix
@Composable
fun TimelineFailed() = Timeline(BrowseState.Failed(UiText.Served(OFFLINE)))

@PreviewTest
@ScreenMatrix
@Composable
fun TimelineFull() =
    Timeline(
        BrowseState.Content,
        sections = listOf(section("2026-11", "November 2026", 1, 23, 0), section("2026-10", "October 2026", 40, 14, 23)),
    )

@PreviewTest
@ScreenMatrix
@Composable
fun TimelineOfflineBanner() =
    Timeline(
        BrowseState.Content,
        banner = UiText.Served(OFFLINE),
        sections = listOf(section("2026-11", "November 2026", 1, 12, 0)),
    )

@Composable
private fun Albums(
    state: BrowseState,
    albums: List<Album> = emptyList(),
    banner: UiText? = null,
) {
    val list = PagedList({ _, _ -> albums to null }, Dispatchers.Unconfined)
    runBlocking { list.ensure(albums.size) }
    CropwrightTheme {
        AlbumsContent(
            state = state,
            banner = banner,
            refreshing = false,
            albums = list,
            onRefresh = {},
            onFavourites = {},
            onAlbum = {},
            cover = { Box(Modifier.fillMaxSize().background(Color(0.25f, 0.4f, 0.55f))) },
        )
    }
}

private fun album(
    n: Int,
    name: String,
    count: Long,
) = Album("a$n", name, "p$n", count, "position", "2026-11-02T10:00:00Z")

@PreviewTest
@ScreenMatrix
@Composable
fun AlbumsLoading() = Albums(BrowseState.Loading)

@PreviewTest
@ScreenMatrix
@Composable
fun AlbumsEmpty() = Albums(BrowseState.Empty)

@PreviewTest
@ScreenMatrix
@Composable
fun AlbumsFailed() = Albums(BrowseState.Failed(UiText.Served(OFFLINE)))

@PreviewTest
@ScreenMatrix
@Composable
fun AlbumsFull() =
    Albums(
        BrowseState.Content,
        listOf(album(1, "Summer at the lake", 148), album(2, "Birthdays", 1), album(3, "A very long album name that wraps onto a second line", 2300)),
    )

@Composable
private fun Chrome(state: ViewerState) {
    CropwrightTheme {
        Box(Modifier.fillMaxSize().background(Color.Black)) {
            ViewerChrome(state, onClose = {}, onFavourite = {}, onInfo = {}, onShowOriginal = {}, onPlayMotion = {}, modifier = Modifier.fillMaxSize())
        }
    }
}

@PreviewTest
@ScreenMatrix
@Composable
fun ViewerPreview() = Chrome(ViewerState(photo = photo(1)))

@PreviewTest
@ScreenMatrix
@Composable
fun ViewerFavouriteLoadingOriginal() =
    Chrome(ViewerState(photo = photo(5, hdr = PhotoHdr.GAIN_MAP), original = OriginalState.Loading(3_500_000uL, 9_000_000uL)))

@PreviewTest
@ScreenMatrix
@Composable
fun ViewerHdrOriginalShown() =
    Chrome(ViewerState(photo = photo(2, hdr = PhotoHdr.GAIN_MAP), original = OriginalState.Ready("/cache/p2", 9_000_000uL), hdrWindow = true))

@PreviewTest
@ScreenMatrix
@Composable
fun ViewerOriginalFailed() =
    Chrome(ViewerState(photo = photo(3), original = OriginalState.Failed(UiText.Served(OFFLINE)), issue = UiText.Served(OFFLINE)))

private val INFO =
    PhotoInfo(
        imageId = "p1",
        fileName = "IMG_2041.jpg",
        fileSizeBytes = 4_800_000uL,
        fileFormat = "JPEG",
        width = 4032u,
        height = 3024u,
        mediaKind = MediaKind.PHOTO,
        panorama = null,
        motionNote = null,
        hdrKind = PhotoHdr.GAIN_MAP,
        hdrLabel = "HDR (gain map)",
        title = "Dinner by the lake",
        caption = null,
        keywords = listOf("lake", "dinner"),
        takenLocal = "2026-11-02T18:41:00",
        takenUtc = null,
        offsetMinutes = null,
        cameraMake = "Google",
        cameraModel = "Pixel 9",
        lensModel = null,
        focalLengthMm = 6.9,
        focalLength35mm = null,
        placeLabel = "Lake Tahoe, California",
        albums = listOf(AlbumRef("a1", "Summer at the lake")),
        people = emptyList(),
        objects = emptyList(),
        files = emptyList(),
        textOcr = null,
        favourite = false,
        phoneHints = emptyList(),
    )

@Composable
private fun Info(state: InfoState) {
    CropwrightTheme {
        Box(Modifier.fillMaxWidth().height(900.dp).background(MaterialTheme.colorScheme.surface)) {
            InfoBody(state, onRetry = {})
        }
    }
}

@PreviewTest
@TallScreenMatrix
@Composable
fun InfoLoading() = Info(InfoState.Loading)

@PreviewTest
@TallScreenMatrix
@Composable
fun InfoFailed() = Info(InfoState.Failed(UiText.Served(OFFLINE)))

@PreviewTest
@TallScreenMatrix
@Composable
fun InfoFull() = Info(InfoState.Loaded(INFO))
