package io.github.davidamacey.cropwright.support

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class ServerAddressTest {
  @Test
  fun addressWithoutASchemeIsHttps() {
    assertEquals("https://photos.example.org", ServerAddress.normalise("photos.example.org"))
    assertEquals("https://photos.example.org", ServerAddress.normalise(" https://photos.example.org/ "))
    assertEquals("http://192.168.1.20:4603", ServerAddress.normalise("http://192.168.1.20:4603"))
  }

  @Test
  fun nonsenseIsNotAnAddress() {
    listOf("", "   ", "not an address", "ftp://example.org", "https://", "nodot", "https://a.org/?x=1").forEach {
      assertNull("'$it'", ServerAddress.normalise(it))
    }
  }

  @Test
  fun qrCodeIsTheServedPhoneConnect() {
    val payload = ConnectPayload.parse("""{"server_url": "https://photos.example.org", "library": "family"}""")
    assertEquals(ConnectPayload("https://photos.example.org", "family"), payload)
  }

  @Test
  fun qrCodeMayCarryAPairingCodeFromASignedInComputer() {
    val code = "Xk3v9QzR7mA2pL5tYwB8nC4dFhJ6sUeG"
    val payload =
      ConnectPayload.parse("""{"server_url": "https://photos.example.org", "library": "family", "pairing": "$code"}""")
    assertEquals(code, payload?.pairing)
    assertNull(ConnectPayload.parse("""{"server_url": "https://photos.example.org"}""")?.pairing)
  }

  @Test
  fun aMalformedPairingIsTheBrowserPathNotAnError() {
    listOf("short", "has spaces in it, so it is no code", "x".repeat(129)).forEach {
      val payload = ConnectPayload.parse("""{"server_url": "https://photos.example.org", "pairing": "$it"}""")
      assertEquals("https://photos.example.org", payload?.server)
      assertNull("'$it'", payload?.pairing)
    }
  }

  @Test
  fun qrCodeMayLeaveTheLibraryOutAndMayCarryFieldsFromTheFuture() {
    val payload = ConnectPayload.parse("""{"server_url": "photos.example.org", "x": {"y": 1}}""")
    assertEquals(ConnectPayload("https://photos.example.org", null), payload)
  }

  @Test
  fun qrCodeMayCarryTheKeyOfTheServersCertificate() {
    val pin = "BwcHBwcHBwcHBwcHBwcHBwcHBwcHBwcHBwcHBwcHBwc="
    val payload =
      ConnectPayload.parse(
        """{"server_url": "https://10.0.0.5:5185", "library": "family", "pin": "$pin"}""",
      )
    assertEquals(ConnectPayload("https://10.0.0.5:5185", "family", pin), payload)
    assertNull(ConnectPayload.parse("""{"server_url": "https://10.0.0.5:5185"}""")?.pin)
  }

  @Test
  fun aKeyBesideAPlainAddressIsNotACodeOfOurs() {
    assertNull(ConnectPayload.parse("""{"server_url": "http://10.0.0.5:4603", "pin": "BwcH"}"""))
  }

  @Test
  fun qrCodeThatIsNotAPhoneConnectIsRefused() {
    assertNull(ConnectPayload.parse("hello"))
    assertNull(ConnectPayload.parse("""{"server_url": "nonsense"}"""))
    assertNull(ConnectPayload.parse("""{"library": "family"}"""))
  }
}
