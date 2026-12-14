package io.github.davidamacey.cropwright.browse

import io.github.davidamacey.cropwright.core.BrowseInterface
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.CellCover
import io.github.davidamacey.cropwright.core.CoverBox
import io.github.davidamacey.cropwright.core.CoverKind
import io.github.davidamacey.cropwright.core.CoverStyle
import io.mockk.coEvery
import io.mockk.coVerify
import io.mockk.mockk
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class GridCoversTest {
  private val browse = mockk<BrowseInterface>()
  private val session = FakeSession()
  private val face = CoverBox(CoverKind.FACE, CoverStyle.BLUR, 0.1, 0.1, 0.3, 0.3)
  private val asked = mutableListOf<List<String>>()
  private var pending = false

  init {
    coEvery { browse.covers(any(), any()) } answers {
      val ids = firstArg<List<String>>()
      asked += ids
      ids.map { CellCover(it, if (pending) emptyList() else listOf(face), pending) }
    }
  }

  private fun TestScope.covers() =
    GridCovers(
      browse = browse,
      session = session,
      newCancel = { mockk<CancelToken>(relaxed = true) },
      scope = backgroundScope,
      io = StandardTestDispatcher(testScheduler),
    )

  @Test
  fun aCellWithNoAnswerYetIsCoveredWhole() =
    runTest {
      val covers = covers()
      covers.show("a")
      assertEquals(PhotoCover.Unknown, covers.coverOf("a"))
      assertTrue(covers.coverOf("a").coversWhole)
    }

  @Test
  fun cellsThatAppearTogetherAreAskedInOneCallAndDrawTheServedBoxes() =
    runTest {
      val covers = covers()
      covers.show("a")
      covers.show("b")
      covers.show("c")
      advanceTimeBy(1_000)
      runCurrent()
      assertEquals(listOf(listOf("a", "b", "c")), asked)
      assertEquals(PhotoCover.Served(listOf(face), pending = false), covers.coverOf("b"))
      assertFalse(covers.coverOf("b").coversWhole)
    }

  @Test
  fun aCellThatLeftTheScreenIsNotAsked() =
    runTest {
      val covers = covers()
      covers.show("a")
      covers.show("b")
      covers.hide("a")
      advanceTimeBy(1_000)
      runCurrent()
      assertEquals(listOf(listOf("b")), asked)
    }

  @Test
  fun aPhotoShownByTwoGridsStaysAskedUntilBothLeave() =
    runTest {
      val covers = covers()
      covers.show("a")
      covers.show("a")
      covers.hide("a")
      session.changes.value = 1uL
      advanceTimeBy(1_000)
      runCurrent()
      assertTrue(asked.any { "a" in it })
    }

  @Test
  fun anAnswerThatIsStillPendingIsAskedAgainAndTheSettledOneIsNot() =
    runTest {
      val covers = covers()
      pending = true
      covers.show("a")
      advanceTimeBy(1_000)
      runCurrent()
      assertTrue(covers.coverOf("a").coversWhole)
      pending = false
      advanceTimeBy(10_000)
      runCurrent()
      assertEquals(listOf(listOf("a"), listOf("a")), asked)
      assertFalse(covers.coverOf("a").coversWhole)
      advanceTimeBy(60_000)
      runCurrent()
      assertEquals(2, asked.size)
    }

  @Test
  fun aChangeOfTheStoreAsksEveryCellOnScreenAgain() =
    runTest {
      val covers = covers()
      covers.show("a")
      advanceTimeBy(1_000)
      runCurrent()
      session.changes.value = 5uL
      advanceTimeBy(1_000)
      runCurrent()
      assertEquals(listOf(listOf("a"), listOf("a")), asked)
    }

  @Test
  fun aCoreThatLeavesAnIdOutCoversItWhole() =
    runTest {
      coEvery { browse.covers(any(), any()) } returns emptyList()
      val covers = covers()
      covers.show("a")
      advanceTimeBy(1_000)
      runCurrent()
      assertTrue(covers.coverOf("a").coversWhole)
      coVerify(exactly = 1) { browse.covers(listOf("a"), any()) }
    }
}
