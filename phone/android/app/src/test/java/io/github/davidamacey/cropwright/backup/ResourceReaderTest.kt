package io.github.davidamacey.cropwright.backup

import java.io.ByteArrayInputStream
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

/** The originals of the fake media store: the bytes by item id, and how often each was opened. */
class FakeOriginals(
  val bytes: MutableMap<Long, ByteArray> = mutableMapOf(),
) : OriginalOpener {
  val opened = mutableListOf<Long>()
  var failWith: IOException? = null

  override fun open(item: MediaItem): ByteArrayInputStream {
    opened += item.id
    failWith?.let { throw it }
    return ByteArrayInputStream(bytes.getValue(item.id))
  }
}

class ResourceReaderTest {
  @get:Rule val tmp = TemporaryFolder()

  private val library = FakeLibrary()
  private val originals = FakeOriginals()

  private fun reader(scheduler: kotlinx.coroutines.test.TestCoroutineScheduler) =
    ResourceReader(library, originals, File(tmp.root, "exports"), StandardTestDispatcher(scheduler))

  private fun item(
    id: Long,
    content: String,
  ): MediaItem {
    originals.bytes[id] = content.toByteArray()
    return photo(id).copy(size = content.length.toLong())
  }

  @Test
  fun theCopyHoldsTheOriginalBytes() =
    runTest {
      val item = item(1, "original bytes with their place tags")

      val file = reader(testScheduler).export(item)

      assertArrayEquals("original bytes with their place tags".toByteArray(), file.readBytes())
    }

  @Test
  fun aCopyThatIsStillThereWithTheSameSizeAndDateIsNotMadeAgain() =
    runTest {
      val item = item(1, "bytes")
      val reader = reader(testScheduler)
      reader.export(item)

      reader.export(item)

      assertEquals(listOf(1L), originals.opened)
    }

  @Test
  fun anItemThatChangedIsCopiedAgain() =
    runTest {
      val reader = reader(testScheduler)
      reader.export(item(1, "before"))

      val changed = item(1, "after!").copy(modifiedSeconds = 1_700_009_999)
      val file = reader.export(changed)

      assertEquals("after!", file.readText())
      assertEquals(2, originals.opened.size)
    }

  @Test
  fun anUnreadableOriginalIsAnExportFailureAndLeavesNoHalfCopy() =
    runTest {
      val item = item(1, "bytes")
      originals.failWith = IOException("the file went away")
      val reader = reader(testScheduler)

      val failure = runCatching { reader.export(item) }.exceptionOrNull()

      assertTrue("$failure", failure is ExportFailed)
      assertFalse(reader.fileOf(item).exists())
      assertEquals(emptyList<String>(), File(tmp.root, "exports").list().orEmpty().toList())
    }

  @Test
  fun aRevokedGrantIsAnExportFailureToo() =
    runTest {
      val item = item(1, "bytes")
      val denying = OriginalOpener { throw SecurityException("no longer granted") }
      val reader = ResourceReader(library, denying, File(tmp.root, "exports"), StandardTestDispatcher(testScheduler))

      val failure = runCatching { reader.export(item) }.exceptionOrNull()

      assertTrue("$failure", failure is ExportFailed)
    }

  @Test
  fun discardingRemovesTheCopyAndTheUploadAddressBesideIt() =
    runTest {
      val item = item(1, "bytes")
      val reader = reader(testScheduler)
      val file = reader.export(item)
      File(file.path + ".tus").writeText("https://server/phone/v1/uploads/abc")

      reader.discard(item)

      assertFalse(file.exists())
      assertFalse(File(file.path + ".tus").exists())
    }

  @Test
  fun referencesAreResolvedToTheirItemsAcrossVolumesAndKinds() =
    runTest {
      library.volumes["external_primary"] =
        FakeLibrary.Volume("v1", 5, mutableListOf(FakeRow(photo(1), 1), FakeRow(video(2), 2), FakeRow(photo(3), 3)))
      library.volumes["1234-ABCD"] =
        FakeLibrary.Volume("sd", 5, mutableListOf(FakeRow(photo(1, volume = "1234-ABCD"), 1)))

      val found =
        reader(testScheduler).resolve(setOf(AssetRef.of("external_primary", 2), AssetRef.of("1234-ABCD", 1), "unknown"))

      assertEquals(setOf(AssetRef.of("external_primary", 2), AssetRef.of("1234-ABCD", 1)), found.keys)
      assertEquals(MediaKind.Video, found.getValue(AssetRef.of("external_primary", 2)).kind)
    }

  @Test
  fun aCopyBlockedInAReadIsInterruptedWhenTheRunIsStopped() {
    val item = item(1, "bytes")
    val reading = CountDownLatch(1)
    val never = CountDownLatch(1)
    val blocked =
      OriginalOpener {
        object : InputStream() {
          override fun read(): Int {
            reading.countDown()
            // Bounded, so that a copy nothing can stop fails the test instead of hanging it.
            never.await(10, TimeUnit.SECONDS)
            return -1
          }
        }
      }
    val reader = ResourceReader(library, blocked, File(tmp.root, "exports"), Dispatchers.IO)

    val stoppedInMillis =
      runBlocking {
        val copy = launch(Dispatchers.Default) { reader.export(item) }
        assertTrue(reading.await(5, TimeUnit.SECONDS))
        val from = System.nanoTime()
        copy.cancelAndJoin()
        TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - from)
      }

    assertTrue("the copy went on for $stoppedInMillis ms", stoppedInMillis < 5_000)
    assertFalse(reader.fileOf(item).exists())
  }
}
