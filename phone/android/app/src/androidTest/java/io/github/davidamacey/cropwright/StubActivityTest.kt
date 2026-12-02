package io.github.davidamacey.cropwright

import android.content.Context
import android.content.Intent
import androidx.annotation.StringRes
import androidx.compose.ui.test.junit4.ComposeTestRule
import androidx.compose.ui.test.junit4.v2.createEmptyComposeRule
import androidx.test.core.app.ActivityScenario
import androidx.test.core.app.ApplicationProvider
import org.junit.After
import org.junit.Rule

/**
 * The base of the screen tests: starts the app in stub mode (debug builds only) with the intent extras of
 * `StubLaunch`, so no server is needed and every state is one launch away.
 */
abstract class StubActivityTest {
  @get:Rule
  val compose: ComposeTestRule = createEmptyComposeRule()

  private var scenario: ActivityScenario<MainActivity>? = null

  /** `stub` is the scenario; `reset` is on unless a test asks to keep what the last launch stored. */
  protected fun launch(
    stub: String = "full",
    start: String = "connect",
    stage: String = "status",
    reset: Boolean = true,
  ): ActivityScenario<MainActivity> {
    scenario?.close()
    val intent =
      Intent(ApplicationProvider.getApplicationContext(), MainActivity::class.java)
        .putExtra("stub", stub)
        .putExtra("stub_start", start)
        .putExtra("stub_stage", stage)
        .putExtra("reset", reset)
    return ActivityScenario.launch<MainActivity>(intent).also { scenario = it }
  }

  @After
  fun closeApp() {
    scenario?.close()
  }

  protected fun waitForTag(
    tag: String,
    timeoutMs: Long = WAIT_MS,
  ) {
    compose.waitUntil(timeoutMs) { compose.onAllNodesWithTagCount(tag) > 0 }
  }

  private fun ComposeTestRule.onAllNodesWithTagCount(tag: String): Int =
    onAllNodes(
      androidx.compose.ui.test
        .hasTestTag(tag),
    ).fetchSemanticsNodes().size

  protected fun string(
    @StringRes id: Int,
  ): String = ApplicationProvider.getApplicationContext<Context>().getString(id)

  protected companion object {
    const val WAIT_MS = 20_000L
  }
}
