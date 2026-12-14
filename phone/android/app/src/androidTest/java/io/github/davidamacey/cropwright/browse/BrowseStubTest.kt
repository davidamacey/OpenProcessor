package io.github.davidamacey.cropwright.browse

import androidx.compose.ui.semantics.SemanticsNode
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.semantics.getOrNull
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertTextEquals
import androidx.compose.ui.test.hasClickAction
import androidx.compose.ui.test.hasTestTag
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.accessibility.enableAccessibilityChecks
import androidx.compose.ui.test.onAllNodesWithTag
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.test.ext.junit.runners.AndroidJUnit4
import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.StubActivityTest
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.Directory
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.core.StubScenario
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith

/**
 * The browse screens in stub mode on an emulator: the core's stub server answers, with the full library, an empty
 * one, a refusing server and an offline one. Pending first Mac run (O4): the Linux host has no KVM.
 */
@RunWith(AndroidJUnit4::class)
class BrowseStubTest : StubActivityTest() {
  @Before
  fun checksOn() {
    compose.enableAccessibilityChecks()
  }

  /** The tabs start with the stub's core open on the library; the scenario applies to that core. */
  private fun launchTabs(scenario: String) = launch(stub = scenario, start = "tabs", stage = "register")

  /** The sentence the stub serves when it refuses or is offline: asked of the core, not repeated here. */
  private fun servedSentence(scenario: StubScenario): String =
    runBlocking {
      try {
        Directory.openStub(scenario).authStatus(CancelToken())
        error("the $scenario stub did not fail")
      } catch (refused: PhoneException.Refused) {
        refused.detail
      } catch (offline: PhoneException.Offline) {
        offline.detail
      }
    }

  private fun label(node: SemanticsNode): String? {
    val description = node.config.getOrNull(SemanticsProperties.ContentDescription)?.joinToString()
    val text = node.config.getOrNull(SemanticsProperties.Text)?.joinToString { it.text }
    return (description ?: text)?.takeIf { it.isNotBlank() }
  }

  private fun assertEveryControlIsLabelled(where: String) {
    val controls = compose.onAllNodes(hasClickAction()).fetchSemanticsNodes()
    assertTrue("$where: no controls found", controls.isNotEmpty())
    controls.forEach { assertTrue("$where: a control has no label: ${it.config}", label(it) != null) }
  }

  private fun tab(label: Int) = compose.onAllNodes(hasText(string(label)) and hasClickAction())[0]

  @Test
  fun aTileStaysCoveredUntilTheCoreHasAnsweredForItAndThenShowsItsPicture() {
    launchTabs("full")
    waitForTag("timeline.tile")
    // The cover read goes through the whole path (grid, bindings, core, the stub's route): no answer would leave the
    // placeholder over the tile for good.
    compose.waitUntil(WAIT_MS) { compose.onAllNodesWithTag("viewer.covered").fetchSemanticsNodes().isEmpty() }
  }

  @Test
  fun theFullLibraryShowsItsPhotosAndOpensTheViewer() {
    launchTabs("full")
    waitForTag("timeline.tile")
    assertEveryControlIsLabelled("timeline, full")
    compose.onAllNodesWithTag("timeline.tile")[0].performClick()
    waitForTag("viewer")
    compose.onNodeWithTag("viewer.favourite").assertIsDisplayed()
    compose.onNodeWithTag("viewer.info").performClick()
    waitForTag("info.sheet")
  }

  @Test
  fun anEmptyLibraryIsEmptyWithOneNextStep() {
    launchTabs("empty")
    waitForTag("browse.empty")
    compose.onNodeWithTag("browse.retry").assertIsDisplayed()
    assertEveryControlIsLabelled("timeline, empty")
  }

  @Test
  fun aRefusingServerIsShownWithTheSentenceItServed() {
    launchTabs("refusing")
    waitForTag("browse.failed.sentence")
    compose.onNodeWithTag("browse.failed.sentence").assertTextEquals(servedSentence(StubScenario.REFUSING))
    compose.onNodeWithTag("browse.retry").assertIsDisplayed()
  }

  @Test
  fun anOfflineServerIsShownWithTheOfflineSentenceItServed() {
    launchTabs("offline")
    waitForTag("browse.failed.sentence")
    compose.onNodeWithTag("browse.failed.sentence").assertTextEquals(servedSentence(StubScenario.OFFLINE))
  }

  @Test
  fun theAlbumsTabListsTheFavouritesAndTheAlbumsAndOpensOne() {
    launchTabs("full")
    waitForTag("timeline.tile")
    tab(R.string.tab_albums).performClick()
    waitForTag("albums.row")
    compose.onNodeWithTag("albums.favourites").assertIsDisplayed()
    assertEveryControlIsLabelled("albums, full")
    compose.onAllNodesWithTag("albums.row")[0].performClick()
    waitForTag("timeline.grid")
    compose.onNodeWithTag("browse.back").performClick()
    waitForTag("albums.list")
  }

  @Test
  fun theFavouritesOpenFromTheAlbumsTab() {
    launchTabs("full")
    waitForTag("timeline.tile")
    tab(R.string.tab_albums).performClick()
    waitForTag("albums.favourites")
    compose.onNodeWithTag("albums.favourites").performClick()
    compose.waitUntil(WAIT_MS) {
      compose.onAllNodes(hasTestTag("timeline.grid") or hasTestTag("browse.empty")).fetchSemanticsNodes().isNotEmpty()
    }
    compose.onNodeWithTag("browse.back").performClick()
    waitForTag("albums.list")
  }
}
