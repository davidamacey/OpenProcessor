package io.github.davidamacey.cropwright.support

import java.security.MessageDigest
import java.security.SecureRandom
import java.util.Base64

/**
 * The proof key of RFC 7636 (method S256): the verifier stays on the phone, the challenge goes to the server,
 * and the one-time code is only worth something to the app that holds the verifier.
 * https://datatracker.ietf.org/doc/html/rfc7636#section-4
 */
class Pkce(
  val verifier: String,
) {
  val challenge: String get() = challengeFor(verifier)

  companion object {
    private val random = SecureRandom()

    fun make(): Pkce = Pkce(randomToken(bytes = 32))

    fun challengeFor(verifier: String): String =
      base64Url(MessageDigest.getInstance("SHA-256").digest(verifier.toByteArray(Charsets.US_ASCII)))

    /** A random URL-safe token (also the `state` of the connect call). */
    fun randomToken(bytes: Int): String = base64Url(ByteArray(bytes).also(random::nextBytes))

    private fun base64Url(data: ByteArray): String = Base64.getUrlEncoder().withoutPadding().encodeToString(data)
  }
}
