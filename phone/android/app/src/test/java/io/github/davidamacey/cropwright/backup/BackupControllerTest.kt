package io.github.davidamacey.cropwright.backup

import io.github.davidamacey.cropwright.core.BackupInterface
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.CheckSummary
import io.github.davidamacey.cropwright.core.FileHashes
import io.github.davidamacey.cropwright.core.ListSummary
import io.github.davidamacey.cropwright.core.LocalResource
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.core.UploadPlan
import io.github.davidamacey.cropwright.core.UploadResult
import io.github.davidamacey.cropwright.core.UploadRole
import io.mockk.coEvery
import io.mockk.coVerify
import io.mockk.every
import io.mockk.mockk
import io.mockk.verify
import java.io.File
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest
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
  private val toRead = mutableListOf<LocalResource>()
  private val due = mutableListOf<UploadPlan>()
  val read = mutableMapOf<String, ByteArray>()
  val sent = mutableMapOf<String, ByteArray>()
  var checks = 0
  var uploadFails: PhoneException? = null

  init {
    every { core.list(any()) } answers
      {
        val listed = firstArg<List<LocalResource>>()
        toRead += listed
        ListSummary(listed.size.toULong(), 0UL, 0UL)
      }
    every { core.toExport(any()) } answers { toRead.take(firstArg<UInt>().toInt()) }
    coEvery { core.hash(any(), any(), any()) } answers
      {
        val ref = firstArg<String>()
        read[ref] = File(thirdArg<String>()).readBytes()
        val resource = toRead.first { it.localRef == ref }
        toRead.remove(resource)
        due += UploadPlan(ref, resource.kind, UploadRole.ORIGINAL, resource.size, "id-$ref", "sha-$ref", null, 0u)
        FileHashes("id-$ref", "sha-$ref", resource.size)
      }
    coEvery { core.check(any()) } answers
      {
        checks++
        CheckSummary(0UL, 0UL, 0UL)
      }
    every { core.dueUploads(any(), any()) } answers { due.take(secondArg<UInt>().toInt()) }
    coEvery { core.tusUpload(any(), any(), any(), any(), any()) } answers
      {
        uploadFails?.let { throw it }
        val ref = firstArg<String>()
        sent[ref] = File(thirdArg<String>()).readBytes()
        due.removeAll { it.localRef == ref }
        UploadResult("id-$ref", "ingested")
      }
  }
}

class BackupControllerTest {
  @get:Rule val tmp = TemporaryFolder()

  private val library = FakeLibrary()
  private val originals = FakeOriginals()
  private val planner = PlannerCore()
  private val token: CancelToken = mockk(relaxed = true)
  private var access = ALL_ACCESS
  private var network: NetworkFacts? = WIFI
  private var rule = UploadNetwork(cellular = false)

  private fun controller(
    scope: TestScope,
    opener: OriginalOpener = originals,
  ): BackupController {
    val io = StandardTestDispatcher(scope.testScheduler)
    val generations = Generations(File(tmp.root, "generations.json"))
    return BackupController(
      core = planner.core,
      scanner = MediaScanner(library, generations, planner.core, io),
      reader = ResourceReader(library, opener, File(tmp.root, "exports"), io),
      access = { access },
      folders = { FolderScope() },
      network = { rule },
      probe = { network },
      newCancel = { token },
      clock = { 1_700_000_000L },
      io = io,
    )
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
}
