package io.github.davidamacey.cropwright

import androidx.compose.runtime.Composable
import com.android.tools.screenshot.PreviewTest
import io.github.davidamacey.cropwright.ui.root.MainTabs
import io.github.davidamacey.cropwright.ui.root.PlaceholderScreen
import io.github.davidamacey.cropwright.ui.theme.CropwrightTheme

/** The shell: the tabs (Photos shown, with the bar or rail) and the two empty screens a later lane fills. */
@PreviewTest
@ScreenMatrix
@Composable
fun ShellTabs() {
    CropwrightTheme { MainTabs(backup = {}, settings = {}) }
}

@PreviewTest
@ScreenMatrix
@Composable
fun ShellAlbumsEmpty() {
    CropwrightTheme { PlaceholderScreen(R.string.tab_albums, R.drawable.ic_photo_album, R.string.albums_placeholder) }
}
