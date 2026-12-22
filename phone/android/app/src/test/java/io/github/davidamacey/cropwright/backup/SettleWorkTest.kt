package io.github.davidamacey.cropwright.backup

import androidx.work.BackoffPolicy
import androidx.work.NetworkType
import org.junit.Assert.assertEquals
import org.junit.Test

class SettleWorkTest {
  @Test
  fun theFirstLookWaitsAsLongAsTheServerSaidAndTheNextOnesDouble() {
    val spec = SettleWork.request(10).workSpec

    assertEquals(10_000L, spec.initialDelay)
    assertEquals(BackoffPolicy.EXPONENTIAL, spec.backoffPolicy)
    assertEquals(10_000L, spec.backoffDelayDuration)
  }

  @Test
  fun aLookSendsNoPhotoSoAnyConnectionWillDo() {
    val spec = SettleWork.request(0).workSpec
    assertEquals(NetworkType.CONNECTED, spec.constraints.requiredNetworkType)
  }
}
