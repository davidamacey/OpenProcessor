package io.github.davidamacey.cropwright.browse

import io.github.davidamacey.cropwright.core.PhotoPage
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class PagedListTest {
  private val asked = mutableListOf<String?>()

  private fun TestScope.list(
    total: Int? = null,
    vararg pages: PhotoPage,
  ): PagedList<io.github.davidamacey.cropwright.core.Photo> {
    var served = 0
    return PagedList(
      fetch = { after, _ ->
        asked += after
        val page = pages[served++]
        page.photos to page.next
      },
      io = StandardTestDispatcher(testScheduler),
      total = total,
    )
  }

  @Test
  fun readsPagesFromTheStartUntilTheWantedIndexIsThere() =
    runTest {
      val items = list(null, page("a", "b", next = "c1"), page("c", "d", next = "c2"), page("e", next = null))
      items.ensure(2)
      assertEquals(listOf<String?>(null, "c1"), asked)
      assertEquals(listOf("a", "b", "c", "d"), items.items.map { it.imageId })
      assertFalse(items.done)
    }

  @Test
  fun theLastPageEndsTheListAndNothingIsAskedAgain() =
    runTest {
      val items = list(null, page("a", next = null))
      items.ensure(5)
      items.ensure(9)
      assertEquals(listOf<String?>(null), asked)
      assertTrue(items.done)
      assertEquals(1, items.size)
    }

  @Test
  fun aKnownTotalIsTheSizeBeforeAnythingIsLoaded() =
    runTest {
      val items = list(3, page("a", "b", "c", next = null))
      assertEquals(3, items.size)
      assertNull(items.itemAt(0))
      items.ensure(0)
      assertEquals("a", items.itemAt(0)?.imageId)
    }

  @Test
  fun anUnknownTotalGrowsWithWhatIsLoaded() =
    runTest {
      val items = list(null, page("a", "b", next = "c1"), page("c", next = null))
      assertEquals(0, items.size)
      items.ensure(0)
      assertEquals(2, items.size)
      items.ensure(2)
      assertEquals(3, items.size)
    }
}
