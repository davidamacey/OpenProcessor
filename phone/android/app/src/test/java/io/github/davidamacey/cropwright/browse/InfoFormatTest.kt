package io.github.davidamacey.cropwright.browse

import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.support.UiText
import io.github.davidamacey.cropwright.ui.root.AppModel
import java.util.Locale
import org.junit.Assert.assertEquals
import org.junit.Test

class InfoFormatTest {
  @Test
  fun aCaptureTimeIsShownInThePersonsLanguage() {
    assertEquals("02.11.2026, 10:05:09", InfoFormat.taken("2026-11-02T10:05:09", Locale.GERMANY))
  }

  @Test
  fun aCaptureTimeInAShapeNobodyPromisedIsShownAsServed() {
    assertEquals("last summer", InfoFormat.taken("last summer", Locale.US))
  }

  @Test
  fun aPhotoThatIsGoneHasTheAppsWordForIt() {
    assertEquals(UiText.Res(R.string.error_photo_gone), AppModel.sentence(PhoneException.Gone("a")))
  }
}
