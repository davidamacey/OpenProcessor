package io.github.davidamacey.cropwright.browse

import android.content.Context
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import io.github.davidamacey.cropwright.core.CoreInterface
import io.github.davidamacey.cropwright.core.SharedAlbumsInterface
import java.util.Locale
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel

/**
 * Everything the browse screens share for one open core: the hub, the picture loader, and the models of the three
 * lists that stay alive while the person moves between tabs. Closed when the library is left.
 */
class BrowseEnvironment(
  val hub: BrowseHub,
  val loader: PictureLoader,
  private val connectivity: Connectivity,
  private val scope: CoroutineScope,
  private val shared: SharedAlbumsInterface,
) : AutoCloseable {
  private val browse get() = hub.browse

  /** What to draw over every thumbnail the grids and the album covers show. */
  val covers: GridCovers by lazy { GridCovers(browse, hub, hub.newCancel, scope, hub.io) }

  val timeline: GridModel by lazy {
    GridModel(hub, scope, hub.io) {
      MonthSections.specs(browse.months(), Locale.getDefault()) { month ->
        {
          after,
          limit,
          ->
          browse.timelinePage(month, after, limit)
        }
      }
    }.also { it.start() }
  }

  val favourites: GridModel by lazy {
    GridModel(hub, scope, hub.io) {
      listOf(SectionSpec("favourites", null, null) { after, limit -> browse.favouritesPage(after, limit) })
    }.also { it.start() }
  }

  private val shareLoaders = mutableMapOf<String, PictureLoader>()

  /** The picture loader of one share: made when the share is first shown, kept while the library is open. */
  fun sharedPictures(shareId: String): PictureLoader =
    synchronized(shareLoaders) {
      shareLoaders.getOrPut(shareId) { ImageLoader.forShare(hub, shared, shareId, loader::placeholderFor) }
    }

  val albums: AlbumsModel by lazy { AlbumsModel(hub, shared, scope).also { it.start() } }

  /**
   * One shared album's photos, or `null` when the phone's copy no longer holds the album (its owner stopped
   * sharing it); the caller starts the model and owns [owner].
   */
  fun sharedAlbum(
    shareId: String,
    albumId: String,
    owner: CoroutineScope,
  ): SharedAlbumModel? = shared.album(shareId, albumId)?.let { SharedAlbumModel(hub, shared, it, owner) }

  /** An album's photos in its served order; the caller starts it and owns [owner]. */
  fun albumGrid(
    albumId: String,
    owner: CoroutineScope,
  ): GridModel =
    GridModel(hub, owner, hub.io) {
      listOf(SectionSpec(albumId, null, null) { after, limit -> browse.albumPage(albumId, after, limit) })
    }

  fun viewerModel(owner: CoroutineScope): ViewerModel =
    ViewerModel(browse, hub, connectivity, hub.newCancel, owner, hub.io)

  override fun close() {
    scope.cancel()
    hub.close()
  }

  companion object {
    fun create(
      core: CoreInterface,
      context: Context,
    ): BrowseEnvironment {
      val hub = BrowseHub(core.browse(), core.cache(), core.syncEngine())
      val loader = ImageLoader.forAndroid(hub)
      val shared = core.sharedAlbums()
      return BrowseEnvironment(
        hub = hub,
        loader = loader,
        connectivity = AndroidConnectivity(context),
        scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate),
        shared = shared,
      )
    }
  }
}

/** Opens the browse environment of [core] for the screens inside [content] and closes it when they leave. */
@Composable
fun BrowseHost(
  core: CoreInterface,
  content: @Composable (BrowseEnvironment) -> Unit,
) {
  val context = LocalContext.current.applicationContext
  val environment = remember(core) { BrowseEnvironment.create(core, context) }
  DisposableEffect(environment) { onDispose { environment.close() } }
  content(environment)
}

/** The viewer over everything, bars included: a full-screen dialog, with its own window for the HDR colour mode. */
@Composable
fun ViewerDialog(
  browse: BrowseEnvironment,
  sequence: () -> PhotoSequence,
  start: Int,
  onClose: () -> Unit,
) {
  val owner = rememberCoroutineScope()
  val model = remember { browse.viewerModel(owner) }
  Dialog(
    onDismissRequest = onClose,
    properties = DialogProperties(usePlatformDefaultWidth = false, decorFitsSystemWindows = false),
  ) {
    Viewer(model = model, sequence = sequence, start = start, loader = browse.loader, onClose = onClose)
  }
}
