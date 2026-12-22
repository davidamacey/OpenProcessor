package io.github.davidamacey.cropwright.backup

import io.github.davidamacey.cropwright.core.AssetDescription
import io.github.davidamacey.cropwright.core.BackupInterface
import io.github.davidamacey.cropwright.core.BackupStatus
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.CheckSummary
import io.github.davidamacey.cropwright.core.DescribeSummary
import io.github.davidamacey.cropwright.core.DeviceInfo
import io.github.davidamacey.cropwright.core.DevicePlatform
import io.github.davidamacey.cropwright.core.DeviceStatus
import io.github.davidamacey.cropwright.core.FileHashes
import io.github.davidamacey.cropwright.core.ListSummary
import io.github.davidamacey.cropwright.core.LocalResource
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.core.ResourceKind
import io.github.davidamacey.cropwright.core.UploadKey
import io.github.davidamacey.cropwright.core.UploadPlan
import io.github.davidamacey.cropwright.core.UploadResult
import io.github.davidamacey.cropwright.core.UploadRole
import io.github.davidamacey.cropwright.core.VerifySummary
import io.github.davidamacey.cropwright.core.WaitingItem
import io.github.davidamacey.cropwright.core.WaitingPage
import io.github.davidamacey.cropwright.support.DeviceFacts
import io.github.davidamacey.cropwright.support.DeviceSettingsValues
import io.mockk.coEvery
import io.mockk.coVerify
import io.mockk.every
import io.mockk.mockk
import io.mockk.verify
import java.io.File
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

private val ALL_ACCESS = BackupAccess(MediaAccess.Full, originals = true)
private val WIFI = NetworkFacts(validated = true, metered = false, roaming = false)
private val MOBILE = NetworkFacts(validated = true, metered = true, roaming = false)

/**
 * The core as the planner behaves: listed resources wait to be read, a read one is checked and, being absent,
 * becomes due, an uploaded one is done. Only what the controller asks of it is modelled.
 */
class PlannerCore {
  val core: BackupInterface = mockk(relaxed = true)
  val toRead = mutableListOf<LocalResource>()
  private val due = mutableListOf<UploadPlan>()

  /** Uploads that failed and wait for their next try: not due, still waiting. */
  private val later = mutableListOf<UploadPlan>()

  /** How many rows one page of the waiting list holds at most. */
  var pageCap = Int.MAX_VALUE
  private val backedOff = mutableSetOf<String>()
  private val inFlight = mutableSetOf<String>()
  val read = mutableMapOf<String, ByteArray>()
  val sent = mutableMapOf<String, ByteArray>()
  val exportFailures = mutableListOf<Pair<String, String>>()
  val uploadFailures = mutableListOf<String>()
  val reconciled = mutableListOf<List<String>>()
  val described = mutableListOf<AssetDescription>()
  val reports = mutableListOf<DeviceInfo>()
  var checks = 0
  var uploadFails: PhoneException? = null

  /** The server took the upload's creation before it failed, so the core kept its address beside the file. */
  var addressKept = false
  val resets = mutableListOf<List<UploadKey>>()
  val dropped = mutableListOf<List<String>>()

  /** Told when an upload has been taken by the server. */
  var onSent: () -> Unit = {}

  /** Originals the server has accepted and not finished with: a description of one of them is skipped. */
  val notProved = mutableSetOf<String>()

  /** The wait the server names while it processes; `null` when it leaves it out. */
  var recheckAfterS: UInt? = 10u

  /** The next upload starts (the core marks it in flight) and never ends: the process is killed there. */
  var killedMidUpload = false

  init {
    every { core.status() } answers
      { BackupStatus(sent.size.toULong(), 0UL, (toRead.size + due.size + later.size).toULong(), 0UL) }
    every { core.waiting(any(), any()) } answers
      {
        val after = firstArg<String?>()
        val queued =
          toRead.map { it.localRef to it.kind } + (due + later).map { it.localRef to it.kind }
        val rest = queued.filter { after == null || it.first > after }.sortedBy { it.first }
        val page = rest.take(minOf(secondArg<UInt>().toInt(), pageCap))
        WaitingPage(
          page.map { WaitingItem(it.first, it.second, 0L, null) },
          page.lastOrNull()?.first?.takeIf { rest.size > page.size },
        )
      }
    every { core.dropOutsideScope(any()) } answers
      {
        val kept = firstArg<List<String>>()
        dropped += kept
        toRead.removeAll { it.localRef !in kept }
        due.removeAll { it.localRef !in kept && it.localRef !in inFlight }
        later.removeAll { it.localRef !in kept }
        0UL
      }
    every { core.list(any()) } answers
      {
        val listed = firstArg<List<LocalResource>>()
        // Like the core, a resource it already holds is not to be read again.
        val held = (toRead.map { it.localRef } + (due + later).map { it.localRef } + sent.keys).toSet()
        toRead += listed.filter { it.localRef !in held }
        ListSummary(listed.size.toULong(), 0UL, 0UL)
      }
    every { core.toExport(any(), any()) } answers
      { toRead.filter { it.localRef !in backedOff }.take(secondArg<UInt>().toInt()) }
    every { core.exportFailed(any(), any(), any(), any(), any()) } answers
      {
        exportFailures += firstArg<String>() to arg<String>(3)
        backedOff += firstArg<String>()
        1_700_000_100L
      }
    coEvery { core.hash(any(), any(), any()) } answers
      {
        val ref = firstArg<String>()
        read[ref] = File(thirdArg<String>()).readBytes()
        val resource = toRead.first { it.localRef == ref }
        toRead.remove(resource)
        val size = resource.size ?: 0UL
        due += UploadPlan(ref, resource.kind, UploadRole.ORIGINAL, size, "id-$ref", "sha-$ref", null, 0u)
        FileHashes("id-$ref", "sha-$ref", size)
      }
    coEvery { core.check(any()) } answers
      {
        checks++
        CheckSummary(0UL, 0UL, 0UL)
      }
    every { core.dueUploads(any(), any()) } answers
      { due.filter { it.localRef !in inFlight }.take(secondArg<UInt>().toInt()) }
    // A row the core holds as in flight is not due again until something puts it back in the queue.
    every { core.resetStaleUploads(any()) } answers
      {
        val live = firstArg<List<UploadKey>>().map { it.localRef }.toSet()
        resets += firstArg<List<UploadKey>>()
        val stale = inFlight.filter { it !in live }
        inFlight.removeAll(stale.toSet())
        stale.size.toULong()
      }
    every { core.uploadFailed(any(), any(), any(), any()) } answers
      {
        uploadFailures += firstArg<String>()
        due.removeAll { it.localRef == firstArg<String>() }
        1_700_000_100L
      }
    coEvery { core.tusUpload(any(), any(), any(), any(), any()) } coAnswers
      {
        val ref = firstArg<String>()
        inFlight += ref
        if (killedMidUpload) {
          killedMidUpload = false
          kotlinx.coroutines.awaitCancellation()
        }
        if (addressKept) File(thirdArg<String>() + ".tus").writeText("https://server/uploads/1")
        // A refused upload is recorded by the core itself, which backs the resource off: it is no longer due.
        uploadFails?.let {
          later += due.filter { plan -> plan.localRef == ref }
          due.removeAll { plan -> plan.localRef == ref }
          inFlight -= ref
          throw it
        }
        sent[ref] = File(thirdArg<String>()).readBytes()
        due.removeAll { it.localRef == ref }
        inFlight -= ref
        onSent()
        UploadResult("id-$ref", "accepted")
      }
    every { core.reconcilePresent(any(), any()) } answers
      {
        reconciled += firstArg<List<String>>()
        0UL
      }
    coEvery { core.verify(any()) } answers
      {
        val processing = notProved.size.toULong()
        VerifySummary(0UL, 0UL, 0UL, 0UL, processing, recheckAfterS.takeIf { processing > 0UL }, null)
      }
    coEvery { core.describe(any(), any()) } answers
      {
        val batch = firstArg<List<AssetDescription>>()
        val skipped = batch.map { it.localRef }.filter { it in notProved }
        described += batch.filter { it.localRef !in skipped }
        DescribeSummary((batch.size - skipped.size).toUInt(), 0u, 0u, 0u, skipped, emptyList())
      }
    coEvery { core.reportDevice(any(), any()) } answers
      {
        reports += firstArg<DeviceInfo>()
        DeviceStatus("backed_up", "Backed up", 0u, 0u, 0u)
      }
  }
}

@OptIn(ExperimentalCoroutinesApi::class)
class BackupControllerTest {
  @get:Rule val tmp = TemporaryFolder()

  private val library = FakeLibrary()
  private val originals = FakeOriginals()
  private val planner = PlannerCore()
  private val token: CancelToken = mockk(relaxed = true)
  private var access = ALL_ACCESS
  private var network: NetworkFacts? = WIFI
  private var rule = UploadNetwork(cellular = false)
  private var settings = DeviceSettingsValues()
  private var chosen = FolderScope()

  private fun controller(
    scope: TestScope,
    opener: OriginalOpener = originals,
    reporting: suspend (suspend () -> Unit) -> Unit = { it() },
  ): BackupController {
    val io = StandardTestDispatcher(scope.testScheduler)
    val generations = Generations(File(tmp.root, "generations.json"))
    return BackupController(
      core = planner.core,
      scanner = MediaScanner(library, generations, planner.core, io),
      reader = ResourceReader(library, opener, File(tmp.root, "exports"), io),
      access = { access },
      folders = { chosen },
      network = { rule },
      probe = { network },
      newCancel = { token },
      clock = { 1_700_000_000L },
      io = io,
      device = DeviceFacts("Pixel", "16", "0.1.0"),
      settings = { settings },
      backlog = DescribeBacklog(File(tmp.root, "describe_backlog.json")),
      reporting = reporting,
    )
  }

  private fun addPhotosInFolders(vararg folders: Pair<Long, String>) {
    val rows =
      folders.map { (id, folder) -> FakeRow(photo(id, folder).copy(size = "bytes of $id".length.toLong()), id) }
    library.volumes["external_primary"] = FakeLibrary.Volume("v1", 10, rows.toMutableList())
    folders.forEach { (id, _) -> originals.bytes[id] = "bytes of $id".toByteArray() }
  }

  private fun addPhotos(vararg ids: Long) {
    val rows = ids.map { FakeRow(photo(it).copy(size = "bytes of $it".length.toLong()), it) }
    library.volumes["external_primary"] = FakeLibrary.Volume("v1", 10, rows.toMutableList())
    ids.forEach { originals.bytes[it] = "bytes of $it".toByteArray() }
  }

  private fun ref(id: Long) = AssetRef.of("external_primary", id)

  @Test
  fun aNewPhotoIsReadHashedFromItsOriginalBytesUploadedFromThemAndTheCopyIsRemoved() =
    runTest {
      addPhotos(1)

      val report = controller(this).run()

      assertEquals("bytes of 1", String(planner.read.getValue(ref(1))))
      assertEquals("bytes of 1", String(planner.sent.getValue(ref(1))))
      assertEquals(1, report.uploaded)
      assertEquals("bytes of 1".length.toLong(), report.uploadedBytes)
      assertEquals(0, report.failed)
      assertEquals(emptyList<String>(), File(tmp.root, "exports").list().orEmpty().toList())
    }

  @Test
  fun everyPhotoOfALargeLibraryIsReadAndUploadedInBatches() =
    runTest {
      addPhotos(*(1L..260L).toList().toLongArray())

      val report = controller(this).run()

      assertEquals(260, report.hashed)
      assertEquals(260, report.uploaded)
    }

  @Test
  fun aPausedBackupStartsNothingAndSaysSo() =
    runTest {
      addPhotos(1)
      settings = DeviceSettingsValues(backupPaused = true)

      val report = controller(this).run()

      assertTrue(report.paused)
      assertEquals(0, report.uploaded)
      verify(exactly = 0) { planner.core.list(any()) }
      coVerify(exactly = 0) { planner.core.tusUpload(any(), any(), any(), any(), any()) }
    }

  @Test
  fun withWifiOnlyOnAMeteredNetworkNothingIsAskedOrUploaded() =
    runTest {
      addPhotos(1)
      network = MOBILE

      val report = controller(this).run()

      assertTrue(report.offline)
      assertEquals(0, report.uploaded)
      assertEquals(0, planner.checks)
      coVerify(exactly = 0) { planner.core.tusUpload(any(), any(), any(), any(), any()) }
    }

  @Test
  fun withCellularAllowedAMeteredNetworkUploads() =
    runTest {
      addPhotos(1)
      network = MOBILE
      rule = UploadNetwork(cellular = true)

      assertEquals(1, controller(this).run().uploaded)
    }

  @Test
  fun withoutAnyAccessNothingIsListed() =
    runTest {
      addPhotos(1)
      access = BackupAccess(MediaAccess.Denied, originals = false)

      val report = controller(this).run()

      assertEquals(Blocked.NoAccess, report.blocked)
      verify(exactly = 0) { planner.core.list(any()) }
    }

  @Test
  fun withoutThePlaceTagPermissionNothingIsReadBecauseTheFilesWouldBeRedacted() =
    runTest {
      addPhotos(1)
      access = BackupAccess(MediaAccess.Full, originals = false)

      val report = controller(this).run()

      assertEquals(Blocked.NoPlaceTags, report.blocked)
      assertTrue(originals.opened.isEmpty())
    }

  @Test
  fun anOriginalThatCannotBeReadIsSkippedAndTheRestGoOn() =
    runTest {
      addPhotos(1, 2, 3)
      val readable = originals.bytes.toMap()
      val flaky =
        OriginalOpener { item ->
          if (item.id ==
            2L
          ) {
            throw java.io.IOException("gone")
          } else {
            java.io.ByteArrayInputStream(readable.getValue(item.id))
          }
        }

      val report = controller(this, flaky).run()

      assertEquals(2, report.uploaded)
      assertEquals(1, report.failed)
      assertTrue(report.lastError.orEmpty().contains("cannot be read"))
      // The core keeps the failure and its back-off; the run does not keep a list of its own.
      assertEquals(listOf(ref(2) to "unreadable"), planner.exportFailures)
    }

  @Test
  fun anAssetTheCoreKnowsButTheLibraryNoLongerHasIsAnExportFailureWithTheGoneCode() =
    runTest {
      addPhotos(1)
      planner.toRead += LocalResource(AssetRef.of("external_primary", 99), ResourceKind.PHOTO, 1L, 10UL, 1L)

      val report = controller(this).run()

      assertEquals(1, report.uploaded)
      assertEquals(listOf(AssetRef.of("external_primary", 99) to "gone"), planner.exportFailures)
    }

  @Test
  fun anOriginalThatCannotBeCopiedAtUploadTimeIsAnUploadFailureTheCoreBacksOff() =
    runTest {
      addPhotos(1)
      var calls = 0
      val opener =
        OriginalOpener { item ->
          // the first open is the read for hashing; the second is the copy for the upload
          if (++calls ==
            2
          ) {
            throw java.io.IOException("gone")
          } else {
            java.io.ByteArrayInputStream(originals.bytes.getValue(item.id))
          }
        }

      val report = controller(this, opener).run()

      assertEquals(0, report.uploaded)
      assertEquals(listOf(ref(1)), planner.uploadFailures)
    }

  @Test
  fun afterAFullScanWithFullAccessTheCoreIsGivenEveryReferenceOfTheWholeLibrary() =
    runTest {
      library.volumes["external_primary"] =
        FakeLibrary.Volume(
          "v1",
          10,
          mutableListOf(FakeRow(photo(1), 1), FakeRow(video(2), 2), FakeRow(photo(3, folder = "Download/"), 3)),
        )
      listOf(1L, 2L, 3L).forEach { originals.bytes[it] = ByteArray(0) }

      controller(this).run()

      // The folder choice is empty here, but the rule is the same with one: all folders, all kinds.
      assertEquals(setOf(ref(1), ref(2), ref(3)), planner.reconciled.single().toSet())
    }

  @Test
  fun underSelectedPhotosAccessNoDeletionIsEverInferred() =
    runTest {
      addPhotos(1)
      access = BackupAccess(MediaAccess.Partial, originals = true)

      controller(this).run()

      assertTrue(planner.reconciled.isEmpty())
    }

  @Test
  fun aVolumeScannedBeforeThatIsNotMountedNowHidesItsAssetsSoNothingIsMarked() =
    runTest {
      addPhotos(1)
      library.volumes["1234-ABCD"] =
        FakeLibrary.Volume("sd", 5, mutableListOf(FakeRow(photo(5, volume = "1234-ABCD"), 1)))
      originals.bytes[5] = ByteArray(0)
      controller(this).run()
      planner.reconciled.clear()

      library.volumes.getValue("1234-ABCD").version = null
      controller(this).run()

      assertTrue(planner.reconciled.isEmpty())
    }

  @Test
  fun anEmptyLibraryAnswerIsNotTakenForEveryAssetBeingDeleted() =
    runTest {
      library.volumes["external_primary"] = FakeLibrary.Volume("v1", 10)

      controller(this).run()

      assertTrue(planner.reconciled.isEmpty())
    }

  @Test
  fun afterTheUploadsThePhotoIsDescribedWithItsFavouriteAndFolderAndNoCaptureTimeOrPlace() =
    runTest {
      library.volumes["external_primary"] =
        FakeLibrary.Volume(
          "v1",
          10,
          mutableListOf(FakeRow(photo(1).copy(favourite = true, takenMillis = 1_699_000_000_000, size = 10), 1)),
        )
      originals.bytes[1] = ByteArray(10)

      val report = controller(this).run()

      val description = planner.described.single()
      assertEquals(ref(1), description.localRef)
      assertEquals(true, description.favourite)
      assertEquals(listOf("Camera"), description.albums)
      // The file carries its own time and place; the phone's DATE_TAKEN is a guess and must not override it.
      assertNull(description.takenUtc)
      assertNull(description.takenLocal)
      assertNull(description.latitude)
      assertNull(description.longitude)
      assertEquals(1, report.described)
    }

  @Test
  fun aPhotoTheServerHasNotFinishedWithIsDescribedByTheNextRunNotDropped() =
    runTest {
      addPhotos(1)
      planner.notProved += ref(1)

      controller(this).run()
      assertTrue(planner.described.isEmpty())

      // The next run is a new controller over the same files; nothing in the library changed, so only the
      // backlog can bring the photo back.
      planner.notProved.clear()
      val report = controller(this).run()

      assertEquals(listOf(ref(1)), planner.described.map { it.localRef })
      assertEquals(1, report.described)
    }

  @Test
  fun aRunTheSystemKillsLosesNoFavouriteOrFolderOfWhatItSent() =
    runTest {
      addPhotos(1, 2)
      val file = File(tmp.root, "describe_backlog.json")
      var atTheKill: String? = null
      planner.onSent = { if (atTheKill == null) atTheKill = if (file.isFile) file.readText() else "" }
      controller(this).run()

      // A killed process cleans nothing up: the next one has only what was on disk, and sees no change in the library.
      file.writeText(checkNotNull(atTheKill))
      planner.described.clear()
      controller(this).run()

      assertEquals(setOf(ref(1), ref(2)), planner.described.map { it.localRef }.toSet())
    }

  @Test
  fun aRunThatLeavesFilesTheServerIsStillWorkingOnSaysWhenToAskAgain() =
    runTest {
      addPhotos(1)
      planner.notProved += ref(1)

      assertEquals(10L, controller(this).run().recheckAfterS)

      planner.recheckAfterS = null
      assertEquals(60L, controller(this).settle(null).recheckAfterS)

      planner.notProved.clear()
      assertNull(controller(this).settle(null).recheckAfterS)
    }

  @Test
  fun aLookAfterTheRunDescribesWhatTheServerFinishedAndReportsAndScansAndSendsNothing() =
    runTest {
      addPhotos(1)
      planner.notProved += ref(1)
      controller(this).run()
      addPhotos(1, 2)
      planner.notProved.clear()

      val report = controller(this).settle("the last run's error")

      assertEquals(listOf(ref(1)), planner.described.map { it.localRef })
      assertEquals(listOf(null, "the last run's error"), planner.reports.map { it.lastError })
      assertEquals(setOf(ref(1)), planner.sent.keys)
      assertEquals(0L, report.scanned)
      assertEquals(emptyList<MediaItem>(), DescribeBacklog(File(tmp.root, "describe_backlog.json")).items())
    }

  @Test
  fun aLookThatCannotReachTheServerKeepsTheDescriptionsAndSaysSo() =
    runTest {
      addPhotos(1)
      planner.notProved += ref(1)
      controller(this).run()
      coEvery { planner.core.verify(any()) } throws PhoneException.Offline("no answer")

      val report = controller(this).settle(null)

      assertTrue(report.offline)
      assertEquals(1, DescribeBacklog(File(tmp.root, "describe_backlog.json")).items().size)
    }

  @Test
  fun aPausedBackupDoesNotLookEither() =
    runTest {
      settings = DeviceSettingsValues(backupPaused = true)

      assertTrue(controller(this).settle(null).paused)
      assertEquals(0, planner.reports.size)
    }

  @Test
  fun aPhotoNotYetUploadedIsNotKeptInTheBacklogWhenItsDescriptionIsSkipped() =
    runTest {
      addPhotos(1)
      network = MOBILE

      controller(this).run()

      assertEquals(emptyList<MediaItem>(), DescribeBacklog(File(tmp.root, "describe_backlog.json")).items())
    }

  @Test
  fun theDeviceIsReportedAfterTheRunWithItsPlatformVersionsAndLastError() =
    runTest {
      addPhotos(1)
      planner.uploadFails = PhoneException.Refused(413.toUShort(), "quota_exceeded", "The library is full.")

      controller(this).run()

      val info = planner.reports.single()
      assertEquals(DevicePlatform.ANDROID, info.platform)
      assertEquals("16", info.osVersion)
      assertEquals("The library is full.", info.lastError)
      assertEquals("2023-11-14T22:13:20Z", info.lastBackupAt)
      assertTrue(info.settings.containsKey("wifi_only"))
    }

  @Test
  fun nothingIsDescribedOrReportedWhenTheRunEndsOffline() =
    runTest {
      addPhotos(1)
      network = MOBILE

      controller(this).run()

      assertTrue(planner.described.isEmpty())
      assertTrue(planner.reports.isEmpty())
    }

  @Test
  fun aLostConnectionKeepsTheCopyForTheNextRunAndEndsTheRunOffline() =
    runTest {
      addPhotos(1, 2)
      planner.uploadFails = PhoneException.Offline("the server cannot be reached")

      val report = controller(this).run()

      assertTrue(report.offline)
      assertEquals(0, report.uploaded)
      assertTrue(File(tmp.root, "exports").listFiles().orEmpty().isNotEmpty())
      coVerify(exactly = 1) { planner.core.tusUpload(any(), any(), any(), any(), any()) }
    }

  @Test
  fun aServerFailureDuringATransferKeepsTheCopyAndItsAddressForTheNextTry() =
    runTest {
      addPhotos(1)
      planner.addressKept = true
      planner.uploadFails = PhoneException.Server(500.toUShort())

      val report = controller(this).run()

      assertEquals(1, report.failed)
      assertFalse(report.offline)
      val kept = File(tmp.root, "exports").list().orEmpty().toSet()
      assertEquals(setOf("${ref(1)}-image", "${ref(1)}-image.tus"), kept)
    }

  @Test
  fun aServerThatRefusesToStartAnUploadLeavesNoCopyBehind() =
    runTest {
      addPhotos(1, 2)
      planner.uploadFails = PhoneException.Server(503.toUShort())

      controller(this).run()

      assertEquals(emptyList<String>(), File(tmp.root, "exports").list().orEmpty().toList())
    }

  private fun exports() = File(tmp.root, "exports").list().orEmpty().toSet()

  private fun copyAndAddress(id: Long) = setOf("${ref(id)}-image", "${ref(id)}-image.tus")

  /** A run whose transfers the server fails part way, so every photo keeps its copy and its upload address. */
  private suspend fun TestScope.runAgainstAFailingServer() {
    planner.addressKept = true
    planner.uploadFails = PhoneException.Server(500.toUShort())
    controller(this).run()
  }

  @Test
  fun aCopyKeptForAnUntickedPhotoIsRemovedWhenTheNextRunStarts() =
    runTest {
      addPhotosInFolders(1L to "DCIM/Camera/", 2L to "WhatsApp/Images/")
      runAgainstAFailingServer()
      val kept = exports()

      chosen = FolderScope(setOf("DCIM/Camera/"))
      network = MOBILE
      controller(this).run()

      assertEquals(copyAndAddress(1) + copyAndAddress(2), kept)
      assertEquals(copyAndAddress(1), exports())
    }

  @Test
  fun halfCopiesAndCopiesNothingWaitsForAreRemovedAndTheRestStayHoweverLongTheQueueIs() =
    runTest {
      addPhotos(1, 2)
      runAgainstAFailingServer()
      File(tmp.root, "exports/${ref(1)}-image.part").writeText("half")
      File(tmp.root, "exports/${ref(99)}-image").writeText("of a photo that is gone")
      planner.pageCap = 1
      network = MOBILE

      controller(this).run()

      assertEquals(copyAndAddress(1) + copyAndAddress(2), exports())
    }

  @Test
  fun anUploadAKilledRunLeftInFlightIsNotSentAfterItsFolderIsUnticked() =
    runTest {
      addPhotosInFolders(1L to "WhatsApp/Images/", 2L to "DCIM/Camera/")
      planner.killedMidUpload = true
      val killed = launch { runCatching { controller(this@runTest).run() } }
      advanceUntilIdle()
      killed.cancel()
      advanceUntilIdle()

      chosen = FolderScope(setOf("DCIM/Camera/"))
      controller(this).run()

      assertEquals(setOf(ref(2)), planner.sent.keys)
      assertEquals(emptySet<String>(), exports())
    }

  @Test
  fun aRefusedUploadIsTheCoresToRetryAndTheRunGoesOn() =
    runTest {
      addPhotos(1)
      planner.uploadFails = PhoneException.Refused(413.toUShort(), "quota_exceeded", "The library is full.")

      val report = controller(this).run()

      assertEquals(1, report.failed)
      assertEquals("The library is full.", report.lastError)
      assertFalse(report.offline)
    }

  @Test
  fun anUploadLeftInFlightByAKilledRunIsQueuedAgainAndSentByTheNextRun() =
    runTest {
      addPhotos(1)
      planner.killedMidUpload = true
      val killed = launch { runCatching { controller(this@runTest).run() } }
      advanceUntilIdle()
      killed.cancel()
      advanceUntilIdle()
      assertEquals(emptyMap<String, ByteArray>(), planner.sent)

      val report = controller(this).run()

      assertEquals(1, report.uploaded)
      assertEquals("bytes of 1", String(planner.sent.getValue(ref(1))))
      // Nothing can be in flight from an earlier process: the live list is empty.
      assertTrue(planner.resets.all { it.isEmpty() })
    }

  @Test
  fun whenTheSystemStopsTheWorkTheCoreIsToldAndTheUploadStaysResumable() =
    runTest {
      addPhotos(1)
      val uploading = CompletableDeferred<Unit>()
      coEvery { planner.core.tusUpload(any(), any(), any(), any(), any()) } coAnswers
        {
          uploading.complete(Unit)
          kotlinx.coroutines.awaitCancellation()
        }

      var outcome: Throwable? = null
      val job =
        launch {
          outcome = runCatching { controller(this@runTest).run() }.exceptionOrNull()
        }
      uploading.await()
      job.cancel()
      advanceUntilIdle()

      assertTrue("$outcome", outcome is CancellationException)
      verify { token.cancel() }
      // Nothing was recorded as failed; the copy stays so the upload continues from the server's offset.
      verify(exactly = 0) { planner.core.uploadFailed(any(), any(), any(), any()) }
      assertTrue(File(tmp.root, "exports").listFiles().orEmpty().isNotEmpty())
      assertNull(planner.sent[ref(1)])
    }

  @Test
  fun aNarrowedChoiceDropsWhatWaitsOutsideTheChosenFolders() =
    runTest {
      addPhotosInFolders(1L to "DCIM/Camera/", 2L to "WhatsApp/Images/")
      chosen = FolderScope(setOf("DCIM/Camera/"))

      controller(this).run()

      assertEquals(listOf(listOf(ref(1))), planner.dropped)
    }

  @Test
  fun underSelectedPhotosAccessNothingIsDroppedForTheChoice() =
    runTest {
      addPhotosInFolders(1L to "DCIM/Camera/", 2L to "WhatsApp/Images/")
      chosen = FolderScope(setOf("DCIM/Camera/"))
      access = BackupAccess(MediaAccess.Partial, originals = true)

      controller(this).run()

      assertTrue(planner.dropped.isEmpty())
    }

  @Test
  fun withAVolumeMissingNothingIsDroppedForTheChoice() =
    runTest {
      addPhotosInFolders(1L to "DCIM/Camera/")
      library.volumes["1234-ABCD"] =
        FakeLibrary.Volume("sd", 5, mutableListOf(FakeRow(photo(5, volume = "1234-ABCD"), 1)))
      originals.bytes[5] = ByteArray(0)
      controller(this).run()
      planner.dropped.clear()

      library.volumes.getValue("1234-ABCD").version = null
      chosen = FolderScope(setOf("DCIM/Camera/"))
      controller(this).run()

      assertTrue(planner.dropped.isEmpty())
    }

  @Test
  fun aFolderUntickedWhileTheRunUploadsIsNotSent() =
    runTest {
      addPhotosInFolders(1L to "DCIM/Camera/", 2L to "WhatsApp/Images/")
      planner.onSent = { chosen = FolderScope(setOf("DCIM/Camera/")) }

      val report = controller(this).run()

      assertEquals(setOf(ref(1)), planner.sent.keys)
      assertEquals(1, report.uploaded)
    }

  @Test
  fun theRunSendsItsReportAsAReportSoLeavingCanWaitForIt() =
    runTest {
      addPhotos(1)

      controller(this, reporting = {}).run()

      assertTrue(planner.reports.isEmpty())
    }

  @Test
  fun aRunLeftBehindByLeavingTheLibraryWritesNoBacklog() =
    runTest {
      addPhotos(1, 2)
      val stuck = CompletableDeferred<Unit>()
      coEvery { planner.core.tusUpload(any(), any(), any(), any(), any()) } coAnswers
        {
          withContext(NonCancellable) { stuck.await() }
          UploadResult("id", "accepted")
        }
      val gate = BackupGate()
      val controller = controller(this)
      val run = launch { gate.run { controller.run() } }
      advanceUntilIdle()
      var left = false
      // Leaving removes the library's folder, the backlog in it; the run must not write it again.
      val backlog = File(tmp.root, "describe_backlog.json")
      val stop =
        launch {
          gate.stopped {
            backlog.delete()
            left = true
          }
        }
      advanceUntilIdle()
      val leftWhileStuck = left

      stuck.complete(Unit)
      run.join()
      stop.join()

      assertTrue(leftWhileStuck)
      assertFalse(backlog.exists())
    }
}
