package io.github.davidamacey.cropwright.ui.root

import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.core.DevicePlatform
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.support.Pkce
import io.github.davidamacey.cropwright.support.UiText
import java.io.File
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

private const val CODE = "Xk3v9QzR7mA2pL5tYwB8nC4dFhJ6sUeG"
private const val SCAN = """{"server_url": "https://photos.example.org", "library": "family", "pairing": "$CODE"}"""

private fun refusal(
  code: String,
  sentence: String = "Served sentence.",
) = Result.failure<String>(PhoneException.Refused(400.toUShort(), code, sentence))

private val PENDING = refusal("authorization_pending", "Waiting.")

/** Joining by approval on the signed-in computer: the scanned pairing, the confirm step, the claim and the polling. */
@OptIn(ExperimentalCoroutinesApi::class)
class PairingTest {
  private lateinit var folder: File
  private lateinit var rig: ModelRig

  @Before
  fun setUp() {
    folder =
      File.createTempFile("pairing", "").apply {
        delete()
        mkdirs()
      }
  }

  @After
  fun tearDown() {
    folder.deleteRecursively()
  }

  private fun TestScope.model(configure: ModelRig.() -> Unit = {}): AppModel {
    rig = ModelRig(testScheduler, folder).apply(configure)
    return AppModel(rig.environment(), this).also {
      it.start()
      advanceUntilIdle()
    }
  }

  private fun TestScope.scanned(model: AppModel) {
    model.useScanned(SCAN)
    advanceUntilIdle()
  }

  @Test
  fun aPairingIsPreviewedAndConfirmedBeforeAnythingIsSent() =
    runTest {
      val model = model()
      scanned(model)
      assertEquals(ConnectState.Confirm(library = "Family photos", account = "Anna"), model.state.value.connect)
      assertTrue(rig.directory.claims.isEmpty())
      assertTrue(rig.directory.polls.isEmpty())
      assertNull(rig.secrets.held["device-key"])
    }

  @Test
  fun aCodeWithoutAPairingStaysOnTheBrowserPath() =
    runTest {
      val model = model()
      model.useScanned("""{"server_url": "https://photos.example.org", "library": "family"}""")
      advanceUntilIdle()
      assertEquals(ConnectState.Offered(listOf("Password")), model.state.value.connect)
    }

  @Test
  fun joiningClaimsWithTheChallengeAndPollsWithTheVerifierUntilApproved() =
    runTest {
      val model = model { directory.tokens = listOf(PENDING, PENDING, Result.success("op_paired_key")) }
      scanned(model)
      model.joinPairing()
      advanceUntilIdle()

      val claim = rig.directory.claims.single()
      assertEquals(CODE, claim.code)
      assertEquals("Pixel", claim.deviceName)
      assertEquals(DevicePlatform.ANDROID, claim.platform)
      assertEquals(3, rig.directory.polls.size)
      assertTrue(rig.directory.polls.all { (code, _) -> code == CODE })
      // The server binds the key to this challenge: the verifier sent on every poll must hash to it.
      assertTrue(rig.directory.polls.all { (_, verifier) -> Pkce.challengeFor(verifier) == claim.challenge })
      assertEquals("op_paired_key", rig.secrets.held["device-key"])
      assertEquals("https://photos.example.org", rig.plain.held["server_url"])
      // The code named the library: it lands on it, as after a browser sign-in.
      assertEquals(Phase.Ready, model.state.value.phase)
      assertEquals("Family photos", model.state.value.libraryName)
    }

  @Test
  fun theFirstAskWaitsOneInterval() =
    runTest {
      val model = model()
      scanned(model)
      model.joinPairing()
      advanceTimeBy(900)
      assertEquals(1, rig.directory.claims.size)
      assertTrue(rig.directory.polls.isEmpty())
      advanceUntilIdle()
      assertEquals(1, rig.directory.polls.size)
    }

  @Test
  fun slowDownIsObeyedAndThePollGoesOn() =
    runTest {
      val model = model { directory.tokens = listOf(refusal("slow_down"), Result.success("op_paired_key")) }
      scanned(model)
      model.joinPairing()
      advanceTimeBy(1_001)
      assertEquals(1, rig.directory.polls.size)
      // one interval was added: the next ask is not due after another interval
      advanceTimeBy(1_500)
      assertEquals(1, rig.directory.polls.size)
      advanceUntilIdle()
      assertEquals(2, rig.directory.polls.size)
      assertEquals("op_paired_key", rig.secrets.held["device-key"])
    }

  @Test
  fun anEndingRefusalStopsThePollAndShowsTheServedSentence() =
    runTest {
      listOf("access_denied", "expired_token", "device_code_invalid").forEach { ending ->
        val model = model { directory.tokens = listOf(PENDING, refusal(ending, "Served: $ending")) }
        scanned(model)
        model.joinPairing()
        advanceUntilIdle()
        assertEquals(ConnectState.Failed(UiText.Served("Served: $ending")), model.state.value.connect)
        assertEquals(ending, 2, rig.directory.polls.size)
        assertNull(ending, rig.secrets.held["device-key"])
        assertEquals(ending, Phase.Connect, model.state.value.phase)
      }
    }

  @Test
  fun aCodeThatIsNotValidShowsTheServedSentenceAndNeverAsksToJoin() =
    runTest {
      val model =
        model {
          directory.preview =
            Result.failure(PhoneException.Refused(401.toUShort(), "device_code_invalid", "That code has run out."))
        }
      scanned(model)
      assertEquals(ConnectState.Failed(UiText.Served("That code has run out.")), model.state.value.connect)
      model.joinPairing()
      advanceUntilIdle()
      assertTrue(rig.directory.claims.isEmpty())
    }

  @Test
  fun aRefusedClaimShowsTheServedSentence() =
    runTest {
      val model =
        model {
          directory.claim =
            Result.failure(PhoneException.Refused(401.toUShort(), "device_code_invalid", "Someone else joined first."))
        }
      scanned(model)
      model.joinPairing()
      advanceUntilIdle()
      assertEquals(ConnectState.Failed(UiText.Served("Someone else joined first.")), model.state.value.connect)
      assertTrue(rig.directory.polls.isEmpty())
    }

  @Test
  fun aServerThatStaysUnreachableEndsTheWait() =
    runTest {
      val model = model { directory.tokens = listOf(Result.failure(PhoneException.Offline("The network is down."))) }
      scanned(model)
      model.joinPairing()
      advanceUntilIdle()
      assertEquals(ConnectState.Failed(UiText.Served("The network is down.")), model.state.value.connect)
      assertEquals(5, rig.directory.polls.size)
    }

  @Test
  fun aBriefOutageDuringTheWaitIsRiddenOut() =
    runTest {
      val model =
        model {
          directory.tokens =
            listOf(Result.failure(PhoneException.Offline("The network is down.")), Result.success("op_paired_key"))
        }
      scanned(model)
      model.joinPairing()
      advanceUntilIdle()
      assertEquals("op_paired_key", rig.secrets.held["device-key"])
    }

  @Test
  fun theWaitEndsWhenTheCodesLifetimeDoes() =
    runTest {
      val model = model { directory.tokens = listOf(PENDING) }
      scanned(model)
      model.joinPairing()
      advanceUntilIdle()
      assertEquals(ConnectState.Failed(UiText.Res(R.string.error_pairing_expired)), model.state.value.connect)
      assertEquals(60, rig.directory.polls.size)
    }

  @Test
  fun cancellingWhileWaitingStopsTheCallsAndLeavesNothingBehind() =
    runTest {
      val model = model { directory.tokens = listOf(PENDING) }
      scanned(model)
      model.joinPairing()
      advanceTimeBy(2_500)
      assertEquals(ConnectState.AwaitingApproval("Family photos"), model.state.value.connect)
      model.cancelPairing()
      val seen = rig.directory.polls.size
      advanceUntilIdle()
      assertEquals(seen, rig.directory.polls.size)
      assertEquals(ConnectState.Empty, model.state.value.connect)
      assertEquals("", model.state.value.address)
      assertNull(rig.secrets.held["device-key"])
    }

  @Test
  fun cancellingTheConfirmStepSendsNothing() =
    runTest {
      val model = model()
      scanned(model)
      model.cancelPairing()
      assertEquals(ConnectState.Empty, model.state.value.connect)
      assertTrue(rig.directory.claims.isEmpty())
    }

  @Test
  fun signInInsteadTakesTheBrowserPath() =
    runTest {
      val model = model()
      scanned(model)
      model.signInInstead()
      advanceUntilIdle()
      assertTrue(rig.directory.claims.isEmpty())
      assertEquals("op_secret", rig.secrets.held["device-key"])
      assertEquals(Phase.Ready, model.state.value.phase)
    }
}
