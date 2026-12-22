package io.github.davidamacey.cropwright

import android.util.Base64
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.lifecycle.ViewModelProvider
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import io.github.davidamacey.cropwright.ui.root.AppViewModel
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Pairing from the scanned code to the tabs. The emulator has no code to look at, so the text a scan gives is handed
 * to the app where the scanner hands it; every step after that is the app's own.
 *
 * With no arguments it runs against the core's stub server. `scripts/gate_e2e.sh` runs it live: `-e payload <base64
 * of the QR code's text>` while the other side approves the phone; the app then stays connected for the gate's steps.
 */
@RunWith(AndroidJUnit4::class)
class PairingGateTest : StubActivityTest() {
  private val payload: String? = InstrumentationRegistry.getArguments().getString("payload")

  @Test
  fun aScannedCodeJoinsTheLibraryOnceItIsApproved() {
    val scenario = if (payload == null) launch() else ActivityScenario.launch(MainActivity::class.java)
    val code = payload?.let { String(Base64.decode(it, Base64.DEFAULT)) } ?: STUB_CODE
    // The scanner opens from this screen; before it shows, the app is still reading what it stored.
    waitForTag("connect.address")
    scenario.onActivity { ViewModelProvider(it)[AppViewModel::class.java].model.useScanned(code) }
    waitForTag("connect.join")
    compose.onNodeWithTag("connect.join").performClick()
    if (payload == null) {
      // The stub's code names a library its list does not hold, so the app asks.
      waitForTag("library.row.family-photos")
      compose.onNodeWithTag("library.row.family-photos").performClick()
    }
    compose.waitUntil(APPROVAL_MS) {
      compose.onAllNodes(hasText(string(R.string.tab_backup))).fetchSemanticsNodes().isNotEmpty()
    }
    if (payload != null) scenario.close()
  }

  private companion object {
    const val APPROVAL_MS = 120_000L
    const val STUB_CODE =
      """{"server_url":"https://photos.example.org","library":"family-photos","pairing":"stub-pairing-code"}"""
  }
}
