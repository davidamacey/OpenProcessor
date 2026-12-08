package io.github.davidamacey.cropwright.support

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PkceTest {
  /** RFC 7636 appendix B: the verifier and challenge the RFC itself gives. */
  @Test
  fun challengeMatchesTheRfc7636Example() {
    assertEquals(
      "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM",
      Pkce.challengeFor("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"),
    )
  }

  @Test
  fun everyVerifierIsNewAndLongEnough() {
    val first = Pkce.make()
    assertNotEquals(first.verifier, Pkce.make().verifier)
    assertTrue(first.verifier.length >= 43)
    assertFalse(first.verifier.contains("="))
    assertEquals(Pkce.challengeFor(first.verifier), first.challenge)
  }

  @Test
  fun randomTokensAreUrlSafe() {
    val token = Pkce.randomToken(16)
    assertTrue(token.matches(Regex("[A-Za-z0-9_-]{22}")))
  }
}
