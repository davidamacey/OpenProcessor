package io.github.davidamacey.cropwright.backup

import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json

/**
 * What the last complete scan of one volume saw. A scan reads only the items modified since `generation` while the
 * `version`, the folder choice (`scope`) and the `access` to the library are the same; any change of one starts a full
 * scan, because granting more photos changes no row. Generation numbers are reset when the version changes
 * (https://developer.android.com/reference/android/provider/MediaStore.MediaColumns#GENERATION_MODIFIED).
 */
@Serializable
data class VolumeMark(
  val version: String,
  val generation: Long,
  val scope: String,
  /** `null` in a mark that does not say, which matches no access. */
  val access: MediaAccess? = null,
)

/** The marks of every volume, in one small file in the app's private folder. */
class Generations(
  private val file: File,
) {
  private val json = Json { ignoreUnknownKeys = true }

  fun mark(volume: String): VolumeMark? = read()[volume]

  /** The volumes a scan has seen. */
  fun volumes(): Set<String> = read().keys

  fun record(
    volume: String,
    mark: VolumeMark,
  ) = write(read() + (volume to mark))

  fun forget() {
    file.delete()
  }

  private fun read(): Map<String, VolumeMark> =
    if (!file.isFile) {
      emptyMap()
    } else {
      try {
        json.decodeFromString<Map<String, VolumeMark>>(file.readText())
      } catch (_: IllegalArgumentException) {
        // A file that cannot be read is no memory: the next scan is a full one, which is always safe.
        emptyMap()
      }
    }

  private fun write(marks: Map<String, VolumeMark>) {
    file.parentFile?.mkdirs()
    val next = File(file.parentFile, "${file.name}.new")
    next.writeText(json.encodeToString(marks))
    Files.move(next.toPath(), file.toPath(), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
  }
}
