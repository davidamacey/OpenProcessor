package io.github.davidamacey.cropwright.ui.root

import io.github.davidamacey.cropwright.core.DevicePlatform
import io.github.davidamacey.cropwright.core.DirectoryInterface
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.support.Pkce
import kotlinx.coroutines.delay

/** The code's own lifetime ran out before the computer approved this phone. */
class PairingTimedOut : Exception("The pairing code ran out")

/**
 * Joins by approval on the signed-in computer: claims the scanned code under this phone's name (binding the PKCE
 * challenge), then asks for the device key every interval (RFC 8628 section 3.5). `authorization_pending` asks again,
 * `slow_down` lengthens the interval by one step, any other refusal ends the wait with its served sentence, and a
 * server that stays unreachable ends it with the last failure. Cancelling the calling coroutine stops the polling.
 */
class PairingPoller(
  private val env: AppEnvironment,
) {
  suspend fun collectKey(
    directory: DirectoryInterface,
    code: String,
  ): String {
    val proof = Pkce.make()
    directory.pairingClaim(code, env.device.name, DevicePlatform.ANDROID, proof.challenge, env.newCancel())
    var interval = env.pairing.intervalMs
    var waited = 0L
    var unreachable = 0
    while (true) {
      delay(interval)
      waited += interval
      try {
        return directory.pairingToken(code, proof.verifier, env.newCancel())
      } catch (error: PhoneException.Refused) {
        when (error.code) {
          PENDING -> {
            unreachable = 0
          }

          SLOW_DOWN -> {
            unreachable = 0
            interval += env.pairing.intervalMs
          }

          else -> {
            throw error
          }
        }
      } catch (error: PhoneException) {
        if (error !is PhoneException.Offline && error !is PhoneException.Server) throw error
        if (++unreachable >= PATIENCE) throw error
      }
      if (waited >= env.pairing.windowMs) throw PairingTimedOut()
    }
  }

  private companion object {
    const val PENDING = "authorization_pending"
    const val SLOW_DOWN = "slow_down"

    /** Failed asks in a row (the server or the network) before the wait ends. */
    const val PATIENCE = 5
  }
}
