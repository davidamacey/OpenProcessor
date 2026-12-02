package io.github.davidamacey.cropwright

import android.content.Intent
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.browser.customtabs.CustomTabsIntent
import androidx.core.net.toUri
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import io.github.davidamacey.cropwright.support.ConnectRequest
import io.github.davidamacey.cropwright.support.stubEnvironment
import io.github.davidamacey.cropwright.ui.root.AppViewModel
import io.github.davidamacey.cropwright.ui.root.RootScreen
import io.github.davidamacey.cropwright.ui.theme.CropwrightTheme
import kotlinx.coroutines.launch

class MainActivity : ComponentActivity() {
  private val viewModel: AppViewModel by viewModels {
    viewModelFactory {
      initializer { AppViewModel(stubEnvironment(application, intent) ?: (application as CropwrightApp).live) }
    }
  }

  override fun onCreate(savedInstanceState: Bundle?) {
    enableEdgeToEdge()
    super.onCreate(savedInstanceState)
    setContent { CropwrightTheme { RootScreen(viewModel.model) } }
    // The server's sign-in page opens in a Custom Tab (RFC 8252: the system browser, never an embedded view,
    // so the person's passkeys and password manager work).
    lifecycleScope.launch {
      repeatOnLifecycle(Lifecycle.State.STARTED) {
        viewModel.browserRequests.collect { url ->
          CustomTabsIntent.Builder().build().launchUrl(this@MainActivity, url.toUri())
        }
      }
    }
    // A redirect that started this process (the app was killed while the browser was open).
    if (savedInstanceState == null) handleRedirect(intent)
  }

  override fun onNewIntent(intent: Intent) {
    super.onNewIntent(intent)
    setIntent(intent)
    handleRedirect(intent)
  }

  private fun handleRedirect(intent: Intent) {
    val data = intent.data ?: return
    if (data.scheme == ConnectRequest.CALLBACK_SCHEME) viewModel.model.onRedirect(data.toString())
  }
}
