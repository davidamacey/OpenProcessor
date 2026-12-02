package io.github.davidamacey.cropwright

import androidx.compose.runtime.Composable
import com.android.tools.screenshot.PreviewTest
import io.github.davidamacey.cropwright.ui.root.MainTabs
import io.github.davidamacey.cropwright.ui.theme.CropwrightTheme

@PreviewTest
@ScreenMatrix
@Composable
fun ShellTabs() {
    CropwrightTheme { MainTabs(settings = {}) }
}
