package io.github.davidamacey.cropwright.status

import io.github.davidamacey.cropwright.core.DeviceInfo
import io.github.davidamacey.cropwright.core.DevicePlatform
import io.github.davidamacey.cropwright.support.DeviceFacts
import io.github.davidamacey.cropwright.support.DeviceSettingsValues

/** What a device report carries (the core adds the counts from its store): one place for the run and the heartbeat. */
object DeviceReport {
  const val MAX_ERROR = 500

  fun info(
    device: DeviceFacts,
    settings: DeviceSettingsValues,
    lastBackupAt: String?,
    lastError: String?,
  ) = DeviceInfo(
    name = device.name,
    platform = DevicePlatform.ANDROID,
    osVersion = device.osVersion,
    appVersion = device.appVersion,
    lastBackupAt = lastBackupAt,
    lastError = lastError?.take(MAX_ERROR),
    settings = settings.reported(),
  )
}
