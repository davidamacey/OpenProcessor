package io.github.davidamacey.cropwright.backup

import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json

/**
 * The uploaded photos whose description (favourite flag, folder) the server could not take yet because it has not
 * finished with their originals. The server answers an upload once it kept the file and analyses it later, so the
 * description waits here for a later run. One small file in the app's private folder; a file that cannot be read is
 * an empty backlog (the description is only convenience, the photo itself is safe).
 */
class DescribeBacklog(
  private val file: File,
) {
  private val json = Json { ignoreUnknownKeys = true }

  fun items(): List<MediaItem> =
    if (!file.isFile) {
      emptyList()
    } else {
      try {
        json.decodeFromString<List<MediaItem>>(file.readText())
      } catch (_: IllegalArgumentException) {
        emptyList()
      }
    }

  fun save(items: List<MediaItem>) {
    if (items.isEmpty()) {
      file.delete()
      return
    }
    file.parentFile?.mkdirs()
    val next = File(file.parentFile, "${file.name}.new")
    next.writeText(json.encodeToString(items))
    Files.move(next.toPath(), file.toPath(), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
  }
}
