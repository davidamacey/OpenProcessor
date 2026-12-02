package io.github.davidamacey.cropwright.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

private val Accent = Color(0xFF609EFF)
private val OnAccent = Color(0xFF00255C)

// Dark only (chapter 17 INTERFACE section 13, rule 1): there is no light scheme and no dynamic colour, so the
// app looks the same on every phone and next to the web app. The accent is the iPhone app's.
private val CropwrightColors =
  darkColorScheme(
    primary = Accent,
    onPrimary = OnAccent,
    background = Color(0xFF111114),
    surface = Color(0xFF111114),
  )

@Composable
fun CropwrightTheme(content: @Composable () -> Unit) {
  MaterialTheme(colorScheme = CropwrightColors, content = content)
}
