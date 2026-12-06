package io.github.davidamacey.cropwright.space

import android.content.IntentSender
import kotlinx.coroutines.CompletableDeferred

/**
 * The system's question as a suspending call that outlives the screen. The request is held here, in an object a
 * ViewModel owns, and the screen only attaches its launcher: when the activity is recreated while the system's dialog
 * is open, the new screen attaches a launcher registered under the same key, the Activity Result API hands it the
 * result, and [deliver] resumes the caller that is still waiting. Nothing about the question lives in a composable.
 * https://developer.android.com/training/basics/intents/result
 * https://developer.android.com/topic/libraries/architecture/saving-states
 */
class ConfirmBridge : SystemConfirm {
  private class Pending(
    val request: IntentSender,
    val answer: CompletableDeferred<Boolean> = CompletableDeferred(),
    var launched: Boolean = false,
  )

  private var launch: ((IntentSender) -> Unit)? = null
  private var pending: Pending? = null

  /** A screen is showing: question asked while none was there is shown now. */
  fun attach(launcher: (IntentSender) -> Unit) {
    launch = launcher
    pending?.takeIf { !it.launched }?.let {
      it.launched = true
      launcher(it.request)
    }
  }

  /** The screen is gone (destroyed, or recreated); the question, if open, stays open. */
  fun detach() {
    launch = null
  }

  /** The person's answer, as the activity result delivered it; ignored when no question is open. */
  fun deliver(agreed: Boolean) {
    pending?.answer?.complete(agreed)
  }

  override suspend fun ask(request: IntentSender): Boolean {
    val question = Pending(request)
    pending = question
    launch?.let {
      question.launched = true
      it(request)
    }
    try {
      return question.answer.await()
    } finally {
      if (pending === question) pending = null
    }
  }
}
