package io.github.davidamacey.cropwright.backup

import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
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
}
