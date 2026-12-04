package io.github.davidamacey.cropwright.browse

import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.core.MonthCount
import io.github.davidamacey.cropwright.core.Photo
import io.github.davidamacey.cropwright.core.PhotoPage
import io.github.davidamacey.cropwright.support.UiText
import java.time.Month
import java.time.YearMonth
import java.time.format.DateTimeParseException
import java.time.format.TextStyle
import java.util.Locale

typealias PhotoFetch = (after: String?, limit: UInt) -> PhotoPage

/** What one run of photos is before it is read: its heading (none for a plain list), its count if known, its read. */
class SectionSpec(
  val key: String,
  val title: UiText?,
  val total: Int?,
  val fetch: PhotoFetch,
)

/** A run of photos on a screen, with the number of the first of them among all the screen's photos. */
class GridSection(
  val key: String,
  val title: UiText?,
  val pages: PagedList<Photo>,
  val offset: Int,
)

/** Where each run starts when the runs are counted as one list. */
class SectionLayout(
  sizes: List<Int>,
) {
  val offsets: List<Int> =
    sizes.runningFold(0) { sum, size -> sum + size }.dropLast(1)

  val size: Int = sizes.sum()

  private val ends = sizes.runningFold(0) { sum, each -> sum + each }.drop(1)

  /** The run and the place in it of the photo with this number among all, or `null` when there is none. */
  fun locate(flat: Int): Pair<Int, Int>? {
    if (flat < 0 || flat >= size) return null
    val run = ends.indexOfFirst { flat < it }
    return run to flat - offsets[run]
  }
}

/** The runs of a screen as one list: what the viewer swipes through. */
class PhotoSequence(
  private val parts: List<PagedList<Photo>>,
) {
  private fun layout() = SectionLayout(parts.map { it.size })

  val size: Int get() = layout().size

  fun photoAt(flat: Int): Photo? = layout().locate(flat)?.let { (run, place) -> parts[run].itemAt(place) }

  suspend fun ensure(flat: Int) {
    val (run, place) = layout().locate(flat) ?: return
    parts[run].ensure(place)
  }
}

/** The timeline's runs: one per month the core counted, newest first, the undated photos last. */
object MonthSections {
  fun specs(
    months: List<MonthCount>,
    locale: Locale,
    fetchFor: (month: String) -> PhotoFetch,
  ): List<SectionSpec> =
    months.map {
      SectionSpec(
        key = it.month,
        title = title(it.month, locale),
        total = it.count.coerceAtMost(Int.MAX_VALUE.toULong()).toInt(),
        fetch = fetchFor(it.month),
      )
    }

  /** `YYYY-MM` as the month's name and year in the person's language; anything else is shown as it was served. */
  fun title(
    month: String,
    locale: Locale,
  ): UiText {
    if (month.isEmpty()) return UiText.Res(R.string.timeline_undated)
    return try {
      val parsed = YearMonth.parse(month)
      UiText.Served("${parsed.month.nameIn(locale)} ${parsed.year}")
    } catch (_: DateTimeParseException) {
      UiText.Served(month)
    }
  }

  private fun Month.nameIn(locale: Locale) = getDisplayName(TextStyle.FULL_STANDALONE, locale)
}
