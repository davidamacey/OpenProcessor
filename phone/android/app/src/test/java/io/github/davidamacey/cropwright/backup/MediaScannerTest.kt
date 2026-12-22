package io.github.davidamacey.cropwright.backup

import io.github.davidamacey.cropwright.core.ResourceKind
import io.mockk.every
import io.mockk.verify
import java.io.File
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestCoroutineScheduler
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class MediaScannerTest {
  @get:Rule val folder = TemporaryFolder()

  private val library = FakeLibrary()
  private val core = RecordingCore()

  private fun scanner(scheduler: TestCoroutineScheduler): Pair<MediaScanner, Generations> {
    val generations = Generations(File(folder.root, "generations.json"))
    return MediaScanner(library, generations, core.core, StandardTestDispatcher(scheduler)) to generations
  }

  private fun volume(
    version: String = "v1",
    generation: Long = 10,
    rows: List<FakeRow> = emptyList(),
  ) = FakeLibrary.Volume(version, generation, rows.toMutableList())

  @Test
  fun theFirstScanListsEveryPhotoAndVideoOfTheChosenFolders() =
    runTest {
      library.volumes["external_primary"] =
        volume(
          rows =
            listOf(
              FakeRow(photo(1), 1),
              FakeRow(video(2), 2),
              FakeRow(photo(3, folder = "Download/"), 3),
            ),
        )
      val (scanner, _) = scanner(testScheduler)

      val report = scanner.scan(FolderScope(setOf("DCIM/Camera/")), MediaAccess.Full)

      assertTrue(report.full)
      assertEquals(setOf(AssetRef.of("external_primary", 1), AssetRef.of("external_primary", 2)), core.refs.toSet())
      assertEquals(listOf(ResourceKind.PHOTO, ResourceKind.VIDEO), core.listed.flatten().map { it.kind })
    }

  @Test
  fun noChosenFolderMeansEveryFolder() =
    runTest {
      library.volumes["external_primary"] =
        volume(rows = listOf(FakeRow(photo(1), 1), FakeRow(photo(2, folder = "Pictures/Screenshots/"), 2)))
      val (scanner, _) = scanner(testScheduler)

      scanner.scan(FolderScope(), MediaAccess.Full)

      assertEquals(2, core.refs.size)
    }

  @Test
  fun aResourceCarriesItsDatesInMillisecondsAndItsSize() =
    runTest {
      library.volumes["external_primary"] = volume(rows = listOf(FakeRow(photo(7), 1)))
      val (scanner, _) = scanner(testScheduler)

      scanner.scan(FolderScope(), MediaAccess.Full)

      val resource = core.listed.single().single()
      assertEquals((1_700_000_007L) * 1000, resource.modifiedMs)
      assertEquals(1_699_000_000_007L, resource.createdMs)
      assertEquals(2_000_007UL, resource.size)
    }

  @Test
  fun aSecondScanWithTheSameVersionListsOnlyWhatChangedSinceTheLastGeneration() =
    runTest {
      val main = volume(generation = 10, rows = listOf(FakeRow(photo(1), 4), FakeRow(photo(2), 9)))
      library.volumes["external_primary"] = main
      val (scanner, generations) = scanner(testScheduler)
      scanner.scan(FolderScope(), MediaAccess.Full)
      assertEquals(10L, generations.mark("external_primary")?.generation)
      core.listed.clear()

      main.generation = 14
      main.rows += FakeRow(photo(3), 12)
      val report = scanner.scan(FolderScope(), MediaAccess.Full)

      assertEquals(false, report.full)
      assertEquals(listOf(AssetRef.of("external_primary", 3)), core.refs)
      assertEquals(10L, library.queries.last().third)
      assertEquals(14L, generations.mark("external_primary")?.generation)
    }

  @Test
  fun aChangedVersionStartsAFullScan() =
    runTest {
      val main = volume(version = "v1", generation = 10, rows = listOf(FakeRow(photo(1), 4), FakeRow(photo(2), 9)))
      library.volumes["external_primary"] = main
      val (scanner, _) = scanner(testScheduler)
      scanner.scan(FolderScope(), MediaAccess.Full)
      core.listed.clear()

      // The store was reset: its generations start again, so a "since 10" query would miss both photos.
      main.version = "v2"
      main.generation = 3
      val report = scanner.scan(FolderScope(), MediaAccess.Full)

      assertTrue(report.full)
      assertEquals(2, core.refs.size)
      assertNull(library.queries.last().third)
    }

  @Test
  fun aNewFolderChoiceStartsAFullScan() =
    runTest {
      library.volumes["external_primary"] =
        volume(rows = listOf(FakeRow(photo(1), 1), FakeRow(photo(2, folder = "Download/"), 2)))
      val (scanner, _) = scanner(testScheduler)
      scanner.scan(FolderScope(setOf("DCIM/Camera/")), MediaAccess.Full)
      core.listed.clear()

      scanner.scan(FolderScope(setOf("DCIM/Camera/", "Download/")), MediaAccess.Full)

      assertEquals(2, core.refs.size)
    }

  @Test
  fun aScanThatFailsDoesNotMoveTheMark() =
    runTest {
      library.volumes["external_primary"] = volume(generation = 10, rows = listOf(FakeRow(photo(1), 1)))
      val (scanner, generations) = scanner(testScheduler)
      every { core.core.list(any()) } throws IllegalStateException("store busy")

      val failure = runCatching { scanner.scan(FolderScope(), MediaAccess.Full) }.exceptionOrNull()

      assertTrue("$failure", failure is IllegalStateException)
      assertNull(generations.mark("external_primary"))
    }

  @Test
  fun aVolumeThatIsNotMountedIsLeftAlone() =
    runTest {
      library.volumes["1234-ABCD"] = volume(version = "sd", rows = listOf(FakeRow(photo(1, volume = "1234-ABCD"), 1)))
      val (scanner, generations) = scanner(testScheduler)
      scanner.scan(FolderScope(), MediaAccess.Full)
      core.listed.clear()

      library.volumes.getValue("1234-ABCD").version = null
      val report = scanner.scan(FolderScope(), MediaAccess.Full)

      assertEquals(0L, report.listed)
      assertEquals("sd", generations.mark("1234-ABCD")?.version)
    }

  @Test
  fun aGrantOfFullAccessListsTheOlderPhotosThatSelectedAccessHid() =
    runTest {
      val main = volume(generation = 10, rows = listOf(FakeRow(photo(2), 9)))
      library.volumes["external_primary"] = main
      val (scanner, _) = scanner(testScheduler)
      scanner.scan(FolderScope(), MediaAccess.Partial)
      core.listed.clear()

      // Granting all photos changes no row: the older one keeps its generation.
      main.rows += FakeRow(photo(1), 4)
      val report = scanner.scan(FolderScope(), MediaAccess.Full)

      assertTrue(report.full)
      assertTrue(AssetRef.of("external_primary", 1) in core.refs)
    }

  @Test
  fun underSelectedPhotosAccessEveryScanIsFullSoNewlyPickedOldPhotosAreListed() =
    runTest {
      val main = volume(generation = 10, rows = listOf(FakeRow(photo(2), 9)))
      library.volumes["external_primary"] = main
      val (scanner, _) = scanner(testScheduler)
      scanner.scan(FolderScope(), MediaAccess.Partial)
      core.listed.clear()

      main.rows += FakeRow(photo(1), 4)
      val report = scanner.scan(FolderScope(), MediaAccess.Partial)

      assertTrue(report.full)
      assertTrue(AssetRef.of("external_primary", 1) in core.refs)
    }

  @Test
  fun aMarkThatDoesNotNameTheAccessMeansAFullScan() =
    runTest {
      library.volumes["external_primary"] = volume(generation = 10, rows = listOf(FakeRow(photo(1), 4)))
      File(folder.root, "generations.json")
        .writeText("""{"external_primary":{"version":"v1","generation":10,"scope":""}}""")
      core.known += "an asset the store already holds"
      val (scanner, _) = scanner(testScheduler)

      val report = scanner.scan(FolderScope(), MediaAccess.Full)

      assertTrue(report.full)
      assertEquals(listOf(AssetRef.of("external_primary", 1)), core.refs)
    }

  @Test
  fun aMarkLeftBehindForAnEmptyStoreGivesAFullScan() =
    runTest {
      library.volumes["external_primary"] = volume(generation = 10, rows = listOf(FakeRow(photo(1), 4)))
      val (scanner, _) = scanner(testScheduler)
      scanner.scan(FolderScope(), MediaAccess.Full)
      // Signed out and in again: the store is new, the mark file was written again by a run that outlived it.
      core.listed.clear()
      core.known.clear()

      val report = scanner.scan(FolderScope(), MediaAccess.Full)

      assertTrue(report.full)
      assertEquals(listOf(AssetRef.of("external_primary", 1)), core.refs)
    }

  @Test
  fun aScanCancelledDuringItsLastReadRecordsNoMark() =
    runTest {
      library.volumes["external_primary"] = volume(generation = 10, rows = listOf(FakeRow(video(1), 4)))
      val (scanner, generations) = scanner(testScheduler)
      var scan: Job? = null
      // The last read of the last kind answers nothing; the run was stopped while it was blocked in it.
      library.onRead = { _, rows ->
        if (rows.isEmpty() && library.queries.last().second == MediaKind.entries.last()) scan?.cancel()
      }

      scan = launch { scanner.scan(FolderScope(), MediaAccess.Full) }
      scan.join()

      assertNull(generations.mark("external_primary"))
    }

  @Test
  fun aCardPulledOutWhileThePhoneIsReadMarksNothingAsDeleted() =
    runTest {
      library.volumes["1234-ABCD"] = volume(version = "sd", rows = listOf(FakeRow(photo(5, volume = "1234-ABCD"), 1)))
      library.volumes["external_primary"] = volume(rows = listOf(FakeRow(photo(1), 1)))
      val (scanner, _) = scanner(testScheduler)
      scanner.scan(FolderScope(), MediaAccess.Full)
      // The card answers no more rows and is gone by the end of the read.
      library.volumes
        .getValue("1234-ABCD")
        .rows
        .clear()
      library.onRead = { volume, _ ->
        if (volume == "external_primary") library.volumes.getValue("1234-ABCD").version = null
      }

      scanner.reconcile(FolderScope(), 1L)

      verify(exactly = 0) { core.core.reconcilePresent(any(), any()) }
    }
}
