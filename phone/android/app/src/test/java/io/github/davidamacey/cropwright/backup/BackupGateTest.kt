package io.github.davidamacey.cropwright.backup

import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class BackupGateTest {
  private val gate = BackupGate()

  @Test
  fun aRunAnswersWhatItDid() =
    runTest {
      assertEquals("done", gate.run { "done" })
    }

  @Test
  fun everyRunThatEndedIsCountedAlsoOneThatFailed() =
    runTest {
      gate.run { "done" }
      runCatching { gate.run<String> { error("no") } }

      assertEquals(2L, gate.ended.value)
    }

  @Test
  fun stoppingEndsTheRunningOnesAndWaitsForThemBeforeItActs() =
    runTest {
      val order = mutableListOf<String>()
      var answered: String? = "not answered"
      val run =
        launch {
          answered =
            gate.run<String> {
              try {
                awaitCancellation()
              } finally {
                order += "run ended"
              }
            }
        }
      runCurrent()
      val stop = launch { gate.stopped { order += "acted" } }
      runCurrent()

      try {
        assertEquals(listOf("run ended", "acted"), order)
        assertNull(answered)
      } finally {
        run.cancelAndJoin()
        stop.cancelAndJoin()
      }
    }

  @Test
  fun noRunStartsWhileStoppedAndRunsStartAgainAfter() =
    runTest {
      val leave = CompletableDeferred<Unit>()
      val stop = launch { gate.stopped { leave.await() } }
      runCurrent()

      val during = gate.run { "ran" }
      leave.complete(Unit)
      stop.join()

      assertNull(during)
      assertEquals("ran", gate.run { "ran" })
    }

  @Test
  fun aRunThatFailsToStopTheActStillOpensTheGate() =
    runTest {
      val failed = runCatching { gate.stopped { error("the server is out of reach") } }

      assertEquals("the server is out of reach", failed.exceptionOrNull()?.message)
      assertEquals("ran", gate.run { "ran" })
    }

  @Test
  fun aCallerThatIsStoppedItselfIsCancelledNotAnswered() =
    runTest {
      var answered = false
      val run =
        launch {
          gate.run { awaitCancellation() }
          answered = true
        }
      runCurrent()

      run.cancelAndJoin()

      assertEquals(false, answered)
    }

  @Test
  fun aSecondRunDoesNotStartBeforeTheFirstEnds() =
    runTest {
      val order = mutableListOf<String>()
      val first = CompletableDeferred<Unit>()
      launch {
        gate.run {
          order += "first started"
          first.await()
          order += "first ended"
        }
      }
      launch { gate.run { order += "second started" } }
      runCurrent()

      val whileTheFirstRan = order.toList()
      first.complete(Unit)
      runCurrent()

      assertEquals(listOf("first started"), whileTheFirstRan)
      assertEquals(listOf("first started", "first ended", "second started"), order)
    }

  @Test
  fun stoppingEndsARunThatIsStillWaitingForItsTurn() =
    runTest {
      var secondStarted = false
      var secondAnswer: String? = "not answered"
      val first = launch { gate.run { awaitCancellation() } }
      val second =
        launch {
          secondAnswer =
            gate.run {
              secondStarted = true
              awaitCancellation()
            }
        }
      runCurrent()
      val stop = launch { gate.stopped {} }
      runCurrent()

      try {
        assertEquals(false, secondStarted)
        assertNull(secondAnswer)
        assertEquals(true, stop.isCompleted)
      } finally {
        first.cancelAndJoin()
        second.cancelAndJoin()
        stop.cancelAndJoin()
      }
    }

  @Test
  fun aReportDoesNotWaitForARun() =
    runTest {
      val run = launch { gate.run { awaitCancellation() } }
      runCurrent()
      var reported: String? = null
      val report = launch { reported = gate.report { "sent" } }
      runCurrent()

      try {
        assertEquals("sent", reported)
      } finally {
        run.cancelAndJoin()
        report.cancelAndJoin()
      }
    }

  @Test
  fun aReportOnItsWayEndsBeforeTheRunsAreStopped() =
    runTest {
      val order = mutableListOf<String>()
      val answer = CompletableDeferred<Unit>()
      val run =
        launch {
          gate.run<Unit> {
            try {
              awaitCancellation()
            } finally {
              order += "run stopped"
            }
          }
        }
      runCurrent()
      val report =
        launch {
          gate.report {
            answer.await()
            order += "report landed"
          }
        }
      runCurrent()
      val stop = launch { gate.stopped { order += "acted" } }
      runCurrent()

      val whileTheReportWasOnItsWay = order.toList()
      answer.complete(Unit)
      runCurrent()

      try {
        assertEquals(emptyList<String>(), whileTheReportWasOnItsWay)
        assertEquals(listOf("report landed", "run stopped", "acted"), order)
      } finally {
        run.cancelAndJoin()
        report.cancelAndJoin()
        stop.cancelAndJoin()
      }
    }

  @Test
  fun noReportStartsWhileStopped() =
    runTest {
      val leave = CompletableDeferred<Unit>()
      val stop = launch { gate.stopped { leave.await() } }
      runCurrent()

      val during = gate.report { "sent" }
      leave.complete(Unit)
      stop.join()

      assertNull(during)
      assertEquals("sent", gate.report { "sent" })
    }

  @Test
  fun aRunThatDoesNotEndIsLeftBehindAfterABound() =
    runTest {
      val stuck = CompletableDeferred<Unit>()
      var acted = false
      val run = launch { gate.run { withContext(NonCancellable) { stuck.await() } } }
      runCurrent()
      val stop = launch { gate.stopped { acted = true } }

      advanceTimeBy(9_000)
      val before = acted
      advanceTimeBy(2_000)
      runCurrent()
      val after = acted
      stuck.complete(Unit)
      run.join()
      stop.join()

      assertEquals(false, before)
      assertEquals(true, after)
    }
}
