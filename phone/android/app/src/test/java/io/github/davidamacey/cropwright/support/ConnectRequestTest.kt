package io.github.davidamacey.cropwright.support

import java.net.URI
import java.net.URLDecoder
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class ConnectRequestTest {
  private fun query(url: String): Map<String, String> =
    URI(url).rawQuery.split('&').associate {
      val (k, v) = it.split('=', limit = 2)
      k to URLDecoder.decode(v, "UTF-8")
    }

  @Test
  fun connectUrlCarriesTheChallengeAndNoSecret() {
    val request = ConnectRequest("https://photos.example.org", "Ana's Pixel", "abc", "xyz", "family")
    val url = request.url()
    assertEquals("/connect/phone", URI(url).path)
    assertEquals(
      mapOf(
        "device_name" to "Ana's Pixel",
        "platform" to "android",
        "challenge" to "abc",
        "state" to "xyz",
        "library" to "family",
      ),
      query(url),
    )
  }

  @Test
  fun serverUnderAPathKeepsItAndLibraryMayBeLeftOut() {
    val request = ConnectRequest("https://example.org/photos", "Pixel", "c", "s", null)
    assertEquals("/photos/connect/phone", URI(request.url()).path)
    assertNull(query(request.url())["library"])
  }

  @Test
  fun redirectIsReadAndAWrongSchemeIsNot() {
    val good = "io.github.davidamacey.cropwright://connect?code=c1&state=s%2B1"
    assertEquals(ConnectResult("c1", "s+1"), ConnectResult.parse(good))
    assertNull(ConnectResult.parse("https://evil.example/connect?code=c1&state=s1"))
    assertNull(ConnectResult.parse("io.github.davidamacey.cropwright://connect?state=s1"))
    assertNull(ConnectResult.parse("io.github.davidamacey.cropwright://connect?code=&state=s1"))
    assertNull(ConnectResult.parse("not a uri"))
  }
}
