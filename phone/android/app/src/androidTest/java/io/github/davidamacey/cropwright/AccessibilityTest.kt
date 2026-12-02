package io.github.davidamacey.cropwright

import androidx.compose.ui.semantics.SemanticsNode
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.semantics.getOrNull
import androidx.compose.ui.test.hasClickAction
import androidx.compose.ui.test.hasSetTextAction
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.isToggleable
import androidx.compose.ui.test.junit4.accessibility.enableAccessibilityChecks
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.onRoot
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.tryPerformAccessibilityChecks
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith

/**
 * "TalkBack labels on every control": every node that can be clicked, toggled or typed into has a text or a content
 * description in the merged semantics tree (what TalkBack reads), and the Accessibility Test Framework's checks
 * (touch target size, contrast, labels) pass on each screen.
 * https://developer.android.com/develop/ui/compose/accessibility/testing
 */
@RunWith(AndroidJUnit4::class)
class AccessibilityTest : StubActivityTest() {
  @Before
  fun checksOn() {
    compose.enableAccessibilityChecks()
  }

  private fun label(node: SemanticsNode): String? {
    val description = node.config.getOrNull(SemanticsProperties.ContentDescription)?.joinToString()
    val text = node.config.getOrNull(SemanticsProperties.Text)?.joinToString { it.text }
    return (description ?: text)?.takeIf { it.isNotBlank() }
  }

  private fun assertEveryControlIsLabelled(where: String) {
    val controls =
      compose
        .onAllNodes(
          hasClickAction() or isToggleable() or hasSetTextAction(),
        ).fetchSemanticsNodes()
    assertTrue("$where: no controls found", controls.isNotEmpty())
    controls.forEach { assertTrue("$where: a control has no label: ${it.config}", label(it) != null) }
    compose.onRoot().tryPerformAccessibilityChecks()
  }

  @Test
  fun theConnectScreenInItsStates() {
    launch()
    waitForTag("connect.empty")
    assertEveryControlIsLabelled("connect, empty")
    compose.onNodeWithTag("connect.address").assertExists()

    launch(stub = "refusing")
    waitForTag("connect.address")
    compose.onNodeWithTag("connect.address").performClick()
    compose.onNodeWithTag("connect.check").performClick()
    waitForTag("connect.error")
    assertEveryControlIsLabelled("connect, failed")

    launch()
    waitForTag("connect.address")
    compose.onNodeWithTag("connect.check").performClick()
    waitForTag("connect.error")
  }

  @Test
  fun theLibraryChoice() {
    launch(start = "library")
    waitForTag("library.row.family-photos")
    assertEveryControlIsLabelled("library")
  }

  @Test
  fun theTabsAndTheSettings() {
    launch(start = "tabs")
    compose.waitUntil(WAIT_MS) {
      compose.onAllNodes(hasText(string(R.string.tab_settings))).fetchSemanticsNodes().isNotEmpty()
    }
    assertEveryControlIsLabelled("tabs")
    compose.onNodeWithText(string(R.string.tab_settings)).performClick()
    waitForTag("settings.wifi")
    assertEveryControlIsLabelled("settings")
  }
}
