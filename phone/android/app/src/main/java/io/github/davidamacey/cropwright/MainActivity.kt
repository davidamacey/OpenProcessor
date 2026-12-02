package io.github.davidamacey.cropwright

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import io.github.davidamacey.cropwright.ui.root.MainTabs
import io.github.davidamacey.cropwright.ui.theme.CropwrightTheme

class MainActivity : ComponentActivity() {
  override fun onCreate(savedInstanceState: Bundle?) {
    enableEdgeToEdge()
    super.onCreate(savedInstanceState)
    setContent {
      CropwrightTheme { MainTabs() }
    }
  }
}
