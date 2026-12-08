package io.github.davidamacey.cropwright

import androidx.compose.ui.test.assertCountEquals
import androidx.compose.ui.test.assertIsOff
import androidx.compose.ui.test.assertIsOn
import androidx.compose.ui.test.assertTextEquals
import androidx.compose.ui.test.hasTestTag
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.isOff
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performTextInput
import androidx.test.ext.junit.runners.AndroidJUnit4
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.Directory
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.core.StubScenario
import kotlinx.coroutines.runBlocking
import org.junit.Test
import org.junit.runner.RunWith

/** The lane's instrumented checks, in stub mode on an emulator (the Linux host has no KVM: the Mac runs these). */
@RunWith(AndroidJUnit4::class)
class ConnectFlowTest : StubActivityTest() {
  private fun enterAddress(
    text: String,
    check: Boolean = true,
  ) {
    waitForTag("connect.address")
    compose.onNodeWithTag("connect.address").performTextInput(text)
    if (check) compose.onNodeWithTag("connect.check").performClick()
  }

  /** The sentence the core's stub serves when it refuses: the test asks the core, it does not repeat the words. */
  private fun servedRefusal(): String =
    runBlocking {
      try {
        Directory.openStub(StubScenario.REFUSING).authStatus(CancelToken())
        error("the refusing stub did not refuse")
      } catch (refused: PhoneException.Refused) {
        refused.detail
      }
    }

  @Test
  fun anAddressThatIsNotOneIsRefusedWithoutAskingTheServer() {
    launch()
    enterAddress("not an address")
    waitForTag("connect.error")
    compose.onNodeWithTag("connect.error").assertTextEquals(
      string(R.string.error_enter_address),
    )
  }

  @Test
  fun aRefusingServerIsShownWithTheSentenceItServed() {
    launch(stub = "refusing")
    enterAddress("photos.example.org")
    waitForTag("connect.error")
    compose.onNodeWithTag("connect.error").assertTextEquals(servedRefusal())
  }

  @Test
  fun aServerThatCannotBeReachedSaysSoAndOffersTryAgain() {
    launch(stub = "offline")
    enterAddress("photos.example.org")
    waitForTag("connect.error")
    compose.onNodeWithTag("connect.retry").assertExists()
  }

  @Test
  fun signingInReachesTheTabs() {
    launch()
    enterAddress("photos.example.org")
    waitForTag("connect.signin")
    compose.onNodeWithTag("connect.signin").performClick()
    waitForTag("library.row.family-photos")
    compose.onNodeWithTag("library.row.family-photos").performClick()
    compose.waitUntil(WAIT_MS) {
      compose.onAllNodes(hasText(string(R.string.tab_backup))).fetchSemanticsNodes().isNotEmpty()
    }
    // The Photos tab and the Photos screen's own title.
    compose.onAllNodesWithText(string(R.string.tab_photos)).assertCountEquals(2)
  }

  @Test
  fun aSwitchSurvivesARestartOfTheApp() {
    launch(start = "tabs")
    compose.waitUntil(WAIT_MS) {
      compose.onAllNodes(hasText(string(R.string.tab_settings))).fetchSemanticsNodes().isNotEmpty()
    }
    compose.onNodeWithText(string(R.string.tab_settings)).performClick()
    waitForTag("settings.wifi")
    compose.onNodeWithTag("settings.wifi").assertIsOn()
    compose.onNodeWithTag("settings.wifi").performClick()
    // The value goes through the settings store and comes back; wait for it rather than assert at once.
    compose.waitUntil(WAIT_MS) {
      compose.onAllNodes(hasTestTag("settings.wifi") and isOff()).fetchSemanticsNodes().isNotEmpty()
    }

    launch(start = "tabs", reset = false)
    compose.waitUntil(WAIT_MS) {
      compose.onAllNodes(hasText(string(R.string.tab_settings))).fetchSemanticsNodes().isNotEmpty()
    }
    compose.onNodeWithText(string(R.string.tab_settings)).performClick()
    waitForTag("settings.wifi")
    compose.onNodeWithTag("settings.wifi").assertIsOff()
  }
}
