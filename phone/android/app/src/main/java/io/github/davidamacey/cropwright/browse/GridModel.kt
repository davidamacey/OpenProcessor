package io.github.davidamacey.cropwright.browse

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.withContext

/**
 * A screen of photos in runs: the timeline's months, the favourites, an album. [read] asks the store for the runs
 * as they are now; the photos of a run are read a page at a time when a tile needs them. A run that was already
 * read to some length is read to that length again, so a change in the store does not blank the tiles.
 */
class GridModel(
  session: BrowseSession,
  scope: CoroutineScope,
  private val io: CoroutineDispatcher,
  private val read: () -> List<SectionSpec>,
) : BrowseModel(session, scope) {
  var sections: List<GridSection> by mutableStateOf(emptyList())
    private set

  val sequence: PhotoSequence get() = PhotoSequence(sections.map { it.pages })

  override suspend fun load(): Int {
    val shown = sections.associate { it.key to it.pages.items.size }
    val specs = withContext(io) { read() }
    val fresh =
      specs.map { spec ->
        val pages = PagedList({ after, limit -> spec.fetch(after, limit).let { it.photos to it.next } }, io, spec.total)
        val keep = shown[spec.key] ?: 0
        if (spec.total == null || keep > 0) pages.ensure(maxOf(keep, 1) - 1)
        spec to pages
      }
    val layout = SectionLayout(fresh.map { it.second.size })
    sections =
      fresh.mapIndexed { index, (spec, pages) -> GridSection(spec.key, spec.title, pages, layout.offsets[index]) }
    return layout.size
  }
}
