package io.github.davidamacey.cropwright

import androidx.compose.runtime.Composable
import com.android.tools.screenshot.PreviewTest
import io.github.davidamacey.cropwright.support.DeviceSettingsValues
import io.github.davidamacey.cropwright.support.UiText
import io.github.davidamacey.cropwright.ui.settings.AboutFacts
import io.github.davidamacey.cropwright.ui.settings.SettingsContent
import io.github.davidamacey.cropwright.ui.theme.CropwrightTheme

private val About = AboutFacts("0.1.0", "https://photos.example.org", "Family photos", "3f9a1c2e")

@Composable
private fun Settings(values: DeviceSettingsValues, issue: UiText? = null) {
    CropwrightTheme { SettingsContent(values, About, issue, onChange = {}, onSignOut = {}) }
}

/** The defaults: Wi-Fi only on, so "Allow cellular data" is shown switched off and disabled. */
@PreviewTest
@TallScreenMatrix
@Composable
fun SettingsDefaults() = Settings(DeviceSettingsValues())

@PreviewTest
@TallScreenMatrix
@Composable
fun SettingsEverythingOn() =
    Settings(
        DeviceSettingsValues(
            wifiOnly = false,
            cellular = true,
            cacheGb = 10,
            freeUpDays = 30,
            deleteSyncUp = true,
            deleteSyncDown = true,
        ),
    )

@PreviewTest
@TallScreenMatrix
@Composable
fun SettingsCacheFailed() = Settings(DeviceSettingsValues(), UiText.Served("The cache folder is not writable."))
