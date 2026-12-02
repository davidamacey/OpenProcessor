package io.github.davidamacey.cropwright.ui.root

import io.github.davidamacey.cropwright.R
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class MainDestinationTest {
  @Test
  fun theShellHasFourTabsInTheOrderOfTheIPhoneApp() {
    assertEquals(
      listOf(MainDestination.Photos, MainDestination.Albums, MainDestination.Backup, MainDestination.Settings),
      MainDestination.entries,
    )
  }

  @Test
  fun everyTabHasItsOwnWordAndIcon() {
    val labels = MainDestination.entries.map { it.label }
    val icons = MainDestination.entries.map { it.icon }
    assertEquals(labels.size, labels.toSet().size)
    assertEquals(icons.size, icons.toSet().size)
    assertTrue(labels.contains(R.string.tab_photos))
  }

  @Test
  fun everyTabHasAnotherRoute() {
    val routes = MainDestination.entries.map { it.route }
    assertEquals(routes.size, routes.toSet().size)
  }
}
