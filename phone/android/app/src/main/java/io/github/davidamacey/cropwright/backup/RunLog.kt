package io.github.davidamacey.cropwright.backup

import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json

/** What started a run. */
enum class Trigger { Periodic, UserInitiated }

/**
 * How many runs each trigger made and what access the last one had: the facts of this phone's backup that nothing
 * else records, kept in a small file the gate reads (`gate_backup.sh`, as the `run` object of the asset list the
 * evaluation kit compares with the server).
 */
@Serializable
data class RunLogValues(
  @SerialName("periodic_runs") val periodicRuns: Int = 0,
  @SerialName("user_initiated_runs") val userInitiatedRuns: Int = 0,
  @SerialName("media_access") val mediaAccess: String = "denied",
  @SerialName("last_run_at") val lastRunAt: String? = null,
  @SerialName("last_error") val lastError: String? = null,
  @SerialName("last_run_bytes") val lastRunBytes: Long = 0,
)

class RunLog(
  private val file: File,
) {
  // The gate and the evaluation kit read every name, so a count of zero is written too.
  private val json =
    Json {
      ignoreUnknownKeys = true
      encodeDefaults = true
    }

  fun read(): RunLogValues =
    if (!file.isFile) {
      RunLogValues()
    } else {
      try {
        json.decodeFromString<RunLogValues>(file.readText())
      } catch (_: IllegalArgumentException) {
        RunLogValues()
      }
    }

  /** One run finished (or was blocked): count it under its trigger and keep the access and the last error. */
  fun record(
    trigger: Trigger,
    access: BackupAccess,
    report: RunReport,
    at: String,
  ) {
    val before = read()
    val next =
      before.copy(
        periodicRuns = before.periodicRuns + if (trigger == Trigger.Periodic) 1 else 0,
        userInitiatedRuns = before.userInitiatedRuns + if (trigger == Trigger.UserInitiated) 1 else 0,
        mediaAccess = access.media.name.lowercase(),
        lastRunAt = at,
        lastError = report.lastError,
        lastRunBytes = report.uploadedBytes,
      )
    file.parentFile?.mkdirs()
    val temporary = File(file.parentFile, "${file.name}.new")
    temporary.writeText(json.encodeToString(next))
    Files.move(temporary.toPath(), file.toPath(), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
  }
}
