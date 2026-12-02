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
 * What the Phones page's QR code carries: `JSON.stringify` of the served `PhoneConnect`,
 * `{"server_url": ..., "library": ...}` (no credential in it).
 */
data class ConnectPayload(
  val server: String,
  val library: String?,
) {
  @Serializable
  private data class Wire(
    @SerialName("server_url") val serverUrl: String,
    val library: String? = null,
  )

  companion object {
    private val json = Json { ignoreUnknownKeys = true }

    fun parse(text: String): ConnectPayload? {
      val wire =
        try {
          json.decodeFromString<Wire>(text)
        } catch (_: IllegalArgumentException) {
          // a SerializationException is one: the text is not the served JSON
          return null
        }
      val server = ServerAddress.normalise(wire.serverUrl) ?: return null
      return ConnectPayload(server, wire.library)
    }
  }
}
