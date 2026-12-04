package io.github.davidamacey.cropwright.browse

import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.support.UiText
import java.util.Locale
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class MonthSectionsTest {
  private val months = listOf(month("2026-11", 3), month("2026-09", 2), month("", 4))

  private fun sections() =
    MonthSections.specs(months, Locale.ENGLISH) { _ ->
      { _, _ -> throw AssertionError("a section is only read when it is shown") }
    }

  @Test
  fun everyMonthBecomesASectionInTheOrderTheCoreGaveItWithItsCount() {
    val specs = sections()
    assertEquals(listOf("2026-11", "2026-09", ""), specs.map { it.key })
    assertEquals(listOf(3, 2, 4), specs.map { it.total })
  }

  @Test
  fun aMonthIsTitledWithItsNameAndYearInThePersonsLanguage() {
    assertEquals(UiText.Served("November 2026"), sections()[0].title)
    assertEquals("novembre 2026", MonthSections.title("2026-11", Locale.FRENCH).let { (it as UiText.Served).text })
  }

  @Test
  fun thePhotosWithoutADateAreTitledWithTheAppsWordForIt() {
    assertEquals(UiText.Res(R.string.timeline_undated), sections()[2].title)
  }

  @Test
  fun aMonthTheCoreServedInAnUnknownShapeIsShownAsItWasServed() {
    assertEquals(UiText.Served("sometime"), MonthSections.title("sometime", Locale.ENGLISH))
  }

  @Test
  fun aFlatPhotoNumberFindsItsMonthAndItsPlaceInIt() {
    val layout = SectionLayout(listOf(3, 2, 4))
    assertEquals(listOf(0, 3, 5), layout.offsets)
    assertEquals(0 to 0, layout.locate(0))
    assertEquals(0 to 2, layout.locate(2))
    assertEquals(1 to 0, layout.locate(3))
    assertEquals(2 to 3, layout.locate(8))
    assertNull(layout.locate(9))
    assertNull(layout.locate(-1))
  }
}
