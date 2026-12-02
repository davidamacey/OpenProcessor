package io.github.davidamacey.cropwright.support

import java.net.URI
import java.net.URISyntaxException
import java.net.URLDecoder
import java.net.URLEncoder

/** What the connect page needs to know (device connect, RFC 8252: the system browser, a private-use scheme, PKCE). */
data class ConnectRequest(
  val server: String,
  val deviceName: String,
  val challenge: String,
  val state: String,
  val library: String?,
) {
  /** `<server>/connect/phone?device_name=&platform=&challenge=&state=&library=` */
  fun url(): String {
    val query =
      buildList {
        add("device_name" to deviceName)
        add("platform" to "android")
        add("challenge" to challenge)
        add("state" to state)
        library?.let { add("library" to it) }
      }.joinToString("&") { (name, value) -> "$name=${URLEncoder.encode(value, "UTF-8")}" }
    return "${server.trimEnd('/')}/connect/phone?$query"
  }

  companion object {
    const val CALLBACK_SCHEME = "io.github.davidamacey.cropwright"
  }
}

/** The one-time code the connect page handed back. */
data class ConnectResult(
  val code: String,
  val state: String,
) {
  companion object {
    /** `io.github.davidamacey.cropwright://connect?code=<code>&state=<state>`; anything else is `null`. */
    fun parse(callback: String): ConnectResult? {
      val uri =
        try {
          URI(callback)
        } catch (_: URISyntaxException) {
          return null
        }
      if (uri.scheme != ConnectRequest.CALLBACK_SCHEME) return null
      val query =
        uri.rawQuery
          ?.split('&')
          ?.mapNotNull { pair -> pair.split('=', limit = 2).takeIf { it.size == 2 } }
          ?.associate { (name, value) -> name to URLDecoder.decode(value, "UTF-8") }
          ?: return null
      val code = query["code"]?.takeIf { it.isNotEmpty() } ?: return null
      val state = query["state"] ?: return null
      return ConnectResult(code, state)
    }
  }
}
