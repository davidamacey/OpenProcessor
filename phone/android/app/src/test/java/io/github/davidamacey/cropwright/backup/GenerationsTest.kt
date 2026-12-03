package io.github.davidamacey.cropwright.backup

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class GenerationsTest {
  @get:Rule val folder = TemporaryFolder()

  private val file get() = File(folder.root, "scan/generations.json")

  @Test
  fun aMarkSurvivesAnotherOpeningOfTheFile() {
    Generations(file).record("external_primary", VolumeMark("v7", 1234, "DCIM/Camera/"))
    Generations(file).record("1234-ABCD", VolumeMark("sd", 5, ""))

    val reopened = Generations(file)
    assertEquals(VolumeMark("v7", 1234, "DCIM/Camera/"), reopened.mark("external_primary"))
    assertEquals(VolumeMark("sd", 5, ""), reopened.mark("1234-ABCD"))
  }

  @Test
  fun aFileThatCannotBeReadIsNoMemoryAndTheNextScanIsFull() {
    file.parentFile?.mkdirs()
    file.writeText("{ this is not json")

    assertNull(Generations(file).mark("external_primary"))
  }

  @Test
  fun anUnknownVolumeHasNoMark() {
    assertNull(Generations(file).mark("external_primary"))
  }
}

class AssetRefTest {
  @Test
  fun theReferenceIsTheHexSha256OfVolumeAndId() {
    assertEquals(
      "9d99dfc89bf1016c582de9ca7ad943d0afcbbef2120196ff292f4beff5374b0c",
      AssetRef.of("external_primary", 42),
    )
  }

  @Test
  fun theSameIdOnAnotherVolumeIsAnotherReference() {
    assertEquals(false, AssetRef.of("external_primary", 42) == AssetRef.of("1234-ABCD", 42))
  }
}
