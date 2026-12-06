package io.github.davidamacey.cropwright.support

import java.net.URI
import java.net.URISyntaxException
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

/** What the person types or scans to name the server. */
object ServerAddress {
  /**
   * `photos.example.org` becomes `https://photos.example.org`; anything that is not an http(s) address with a
   * host (a name with a dot, or `localhost`) and no query or fragment is `null`.
   */
  fun normalise(text: String): String? {
    var address = text.trim()
    if (address.isEmpty() || address.contains(' ')) return null
    if (!address.contains("://")) address = "https://$address"
    address = address.trimEnd('/')
    val uri =
      try {
        URI(address)
      } catch (_: URISyntaxException) {
        return null
      }
    val host = uri.host ?: return null
    val schemeIsWeb = uri.scheme?.lowercase() in setOf("http", "https")
    val hostIsName = host.contains('.') || host == "localhost"
    val bare = uri.rawQuery == null && uri.rawFragment == null
    return address.takeIf { schemeIsWeb && hostIsName && bare }
  }
}

/**
 * What the Phones page's QR code carries: `{"server_url": ..., "library": ...}` and, while the install
 * signs its certificate with its own authority, `"pin"`: the base64 SHA-256 of the key of the certificate the
 * server serves (no credential in it). The app trusts exactly that key for this server, so nothing is installed
 * on the phone.
 */
data class ConnectPayload(
  val server: String,
  val library: String?,
  val pin: String? = null,
  /** The one-time pairing code of a code made on a signed-in computer: this phone is approved there. */
  val pairing: String? = null,
) {
  @Serializable
  private data class Wire(
    @SerialName("server_url") val serverUrl: String,
    val library: String? = null,
    val pin: String? = null,
    val pairing: String? = null,
  )

  companion object {
    private val json = Json { ignoreUnknownKeys = true }

    /** The server's form of a pairing code: base64url, 16 to 128 characters. Anything else is no pairing. */
    private val pairingForm = Regex("^[A-Za-z0-9_-]{16,128}$")

    fun parse(text: String): ConnectPayload? {
      val wire =
        try {
          json.decodeFromString<Wire>(text)
        } catch (_: IllegalArgumentException) {
          // a SerializationException is one: the text is not the served JSON
          return null
        }
      val server = ServerAddress.normalise(wire.serverUrl) ?: return null
      // A key is only a way to trust a server over https: a pin beside a plain address is not a code of ours.
      if (wire.pin != null && !server.startsWith("https://")) return null
      return ConnectPayload(server, wire.library, wire.pin, wire.pairing?.takeIf { pairingForm.matches(it) })
    }
  }
}
