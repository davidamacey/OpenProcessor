package io.github.davidamacey.cropwright.support

import io.github.davidamacey.cropwright.core.StubScenario
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class StubLaunchTest {
  @Test
  fun noStubExtraMeansTheRealApp() {
    assertNull(StubLaunch.parse(emptyMap()))
    assertNull(StubLaunch.parse(mapOf("reset" to true)))
  }

  @Test
  fun aStubExtraNamesTheScenarioAndTheDefaultsFollow() {
    val stub = StubLaunch.parse(mapOf("stub" to "refusing"))!!
    assertEquals(StubScenario.REFUSING, stub.scenario)
    assertEquals(StubLaunch.Stage.Status, stub.stage)
    assertEquals(StubLaunch.Start.Connect, stub.start)
    assertEquals(0L, stub.delayMs)
    assertFalse(stub.reset)
  }

  @Test
  fun everyExtraIsRead() {
    val stub =
      StubLaunch.parse(
        mapOf(
          "stub" to "offline",
          "stub_stage" to "libraries",
          "stub_start" to "tabs",
          "stub_delay" to 2.5,
          "reset" to true,
        ),
      )!!
    assertEquals(
      StubLaunch(StubScenario.OFFLINE, StubLaunch.Stage.Libraries, StubLaunch.Start.Tabs, 2500L, true),
      stub,
    )
  }

  @Test
  fun anUnknownScenarioWordIsTheFullStub() {
    assertEquals(StubScenario.FULL, StubLaunch.parse(mapOf("stub" to "nonsense"))!!.scenario)
    assertTrue(StubLaunch.parse(mapOf("stub" to "full"))!!.scenario == StubScenario.FULL)
  }
}
