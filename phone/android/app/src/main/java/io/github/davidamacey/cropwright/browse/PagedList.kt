package io.github.davidamacey.cropwright.browse

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

/** One page of the core's keyset-paged reads: the items and the cursor of the page after them (`null` on the last). */
typealias PageFetch<T> = (after: String?, limit: UInt) -> Pair<List<T>, String?>

/**
 * One run of a list read from the core a page at a time, in the order it serves. The core's cursor is opaque and
 * only moves forward, so index `n` is reached by reading every page before it. [total] is the count the core
 * served when it is known (a month); without it the list is as long as what was read.
 */
class PagedList<T>(
  private val fetch: PageFetch<T>,
  private val io: CoroutineDispatcher,
  val total: Int? = null,
) {
  var items: List<T> by mutableStateOf(emptyList())
    private set

  var done: Boolean by mutableStateOf(false)
    private set

  private var next: String? = null
  private val reading = Mutex()

  val size: Int get() = total ?: items.size

  fun itemAt(index: Int): T? = items.getOrNull(index)

  /** Reads pages until [index] is there or the list ends. */
  suspend fun ensure(index: Int) {
    if (index < items.size || done) return
    reading.withLock {
      while (!done && items.size <= index) {
        val (got, after) = withContext(io) { fetch(next, PAGE) }
        items = items + got
        next = after
        done = after == null || got.isEmpty()
      }
    }
  }

  private companion object {
    const val PAGE = 200u
  }
}
