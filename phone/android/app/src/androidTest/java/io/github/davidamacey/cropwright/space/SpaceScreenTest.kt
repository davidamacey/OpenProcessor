package io.github.davidamacey.cropwright.space

import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.junit4.v2.createComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.test.ext.junit.runners.AndroidJUnit4
import io.github.davidamacey.cropwright.ui.theme.CropwrightTheme
import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

/** Free up space and Deleting in their states (stub mode: the same states `stub_space` and `stub_deleting` show). */
@RunWith(AndroidJUnit4::class)
class SpaceScreenTest {
  @get:Rule val compose = createComposeRule()

  private val taps = mutableListOf<String>()
  private val space =
    SpaceActions(
      onBack = { taps += "back" },
      onCheck = { taps += "check" },
      onDelete = { taps += "delete" },
      onPickKept = { taps += "keep" },
    )
  private val deleting =
    DeleteSyncActions(
      onBack = { taps += "back" },
      onRefresh = { taps += "refresh" },
      onSwitchUp = { taps += "up" },
      onSwitchDown = { taps += "down" },
      onTrash = { taps += "trash" },
      onKeepInLibrary = { taps += "keepLibrary" },
      onDeleteHere = { taps += "deleteHere" },
      onBackUpAgain = { taps += "backUpAgain" },
      onUndo = { taps += "undo" },
    )

  private fun showSpace(word: String) {
    compose.setContent { CropwrightTheme { FreeUpSpaceContent(checkNotNull(stubSpace(word)), space) } }
  }

  private fun showDeleting(word: String) {
    compose.setContent { CropwrightTheme { DeleteSyncContent(checkNotNull(stubDeleting(word)), deleting) } }
  }

  @Test
  fun theOfferNamesTheServedCountAndAsksBeforeDeleting() {
    showSpace("ready")

    compose.onNodeWithTag("space.count").assertIsDisplayed()
    compose.onNodeWithTag("space.free").performClick()
    compose.onNodeWithText("Delete 297 photos from this phone").assertIsDisplayed()
    assertEquals(emptyList<String>(), taps)
    compose.onNodeWithTag("space.confirm").performClick()
    assertEquals(listOf("delete"), taps)
  }

  @Test
  fun cancellingTheQuestionDeletesNothing() {
    showSpace("ready")

    compose.onNodeWithTag("space.free").performClick()
    compose.onNodeWithText("Cancel").performClick()

    assertEquals(emptyList<String>(), taps)
  }

  private fun showEach(
    word: String,
    tag: String,
  ) {
    showSpace(word)
    compose.onNodeWithTag(tag).assertIsDisplayed()
  }

  @Test
  fun withTheSettingOnNeverTheScreenSaysItIsOff() = showEach("off", "space.off")

  @Test
  fun nothingToFreeSaysSo() = showEach("nothing", "space.empty")

  @Test
  fun doneShowsWhatWasDeleted() = showEach("done", "space.done")

  @Test
  fun aNoToTheSystemQuestionSaysItStopped() = showEach("declined", "space.done")

  @Test
  fun aFailureShowsTheServedSentence() = showEach("failed", "space.error")

  @Test
  fun withoutFullAccessTheScreenAsksForIt() = showEach("access", "space.access")

  @Test
  fun loadingAndDeletingShowProgress() {
    showSpace("checking")
    compose.onNodeWithTag("space.loading").assertIsDisplayed()
  }

  @Test
  fun bothListsAskBeforeActingAndUndoComesAfterATrash() {
    showDeleting("both")

    compose.onNodeWithTag("deleting.trash").performClick()
    compose.onNodeWithText("Move these 14 photos to the server's trash too?").assertIsDisplayed()
    compose.onNodeWithTag("deleting.trash.confirm").performClick()
    compose.onNodeWithTag("deleting.delete").performClick()
    compose.onNodeWithTag("deleting.delete.confirm").performClick()
    assertEquals(listOf("trash", "deleteHere"), taps)
  }

  @Test
  fun aFinishedTrashOffersUndo() {
    showDeleting("done")

    compose.onNodeWithTag("deleting.done").assertIsDisplayed()
    compose.onNodeWithTag("deleting.undo").performClick()
    assertEquals(listOf("undo"), taps)
  }

  @Test
  fun withBothSwitchesOffTheScreenSaysSoAndOffersNothing() {
    showDeleting("off")

    compose.onNodeWithTag("deleting.empty").assertIsDisplayed()
    compose.onNodeWithTag("deleting.switch.up").performClick()
    assertEquals(listOf("up"), taps)
  }

  @Test
  fun withoutAccessDeletingHereIsDisabled() {
    val state = checkNotNull(stubDeleting("both")).copy(needsAccess = true)
    compose.setContent { CropwrightTheme { DeleteSyncContent(state, deleting) } }

    compose.onNodeWithTag("deleting.delete").assertIsNotEnabled()
    compose.onNodeWithTag("deleting.access").assertIsDisplayed()
  }
}
