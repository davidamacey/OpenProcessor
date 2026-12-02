package io.github.davidamacey.cropwright.support

/**
 * The step that sends the person to the server's own sign-in page. It returns the redirect at once when there is
 * no browser (stub mode), or `null` when the system browser was opened: the redirect then comes back later
 * through the activity's intent filter (`AppModel.onRedirect`).
 */
fun interface SignInStarter {
  suspend fun begin(request: ConnectRequest): String?
}
