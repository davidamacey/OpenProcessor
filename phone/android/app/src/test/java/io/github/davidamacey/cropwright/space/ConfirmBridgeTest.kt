package io.github.davidamacey.cropwright.space

import android.content.IntentSender
import io.mockk.mockk
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.async
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class ConfirmBridgeTest {
  private val request: IntentSender = mockk()

  @Test
  fun theQuestionIsLaunchedAndTheAnswerResumesTheCaller() =
    runTest {
      val bridge = ConfirmBridge()
      val launched = mutableListOf<IntentSender>()
      bridge.attach { launched += it }
      val answer = async { bridge.ask(request) }
      advanceUntilIdle()

      assertEquals(listOf(request), launched)
      bridge.deliver(true)
      assertTrue(answer.await())
    }

  @Test
  fun aScreenRecreatedWhileTheQuestionIsOpenReceivesTheAnswerOnTheSameRequest() =
    runTest {
      val bridge = ConfirmBridge()
      bridge.attach {}
      val answer = async { bridge.ask(request) }
      advanceUntilIdle()

      bridge.detach() // the activity is destroyed
      val relaunched = mutableListOf<IntentSender>()
      bridge.attach { relaunched += it } // the new activity registers its launcher
      bridge.deliver(false) // the system's answer reaches the new launcher
      assertFalse(answer.await())
      assertEquals("a question already on screen is not asked twice", emptyList<IntentSender>(), relaunched)
    }

  @Test
  fun aQuestionAskedWhileNoScreenIsAttachedIsLaunchedWhenOneAttaches() =
    runTest {
      val bridge = ConfirmBridge()
      val answer = async { bridge.ask(request) }
      advanceUntilIdle()

      val launched = mutableListOf<IntentSender>()
      bridge.attach { launched += it }
      assertEquals(listOf(request), launched)
      bridge.deliver(true)
      assertTrue(answer.await())
    }

  @Test
  fun anAnswerWithNoQuestionIsIgnored() {
    // smoke: delivering an answer nobody asked for does not throw
    ConfirmBridge().deliver(true)
  }
}
