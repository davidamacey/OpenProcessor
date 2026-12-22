package io.github.davidamacey.cropwright.space

import io.github.davidamacey.cropwright.backup.AssetRef
import io.github.davidamacey.cropwright.backup.MediaItem

/** A phone library the tests drive: the items it holds, by reference. */
class FakeAssets(
  items: List<MediaItem>,
  private val folders: Map<String, Set<String>> = emptyMap(),
) : PhoneAssets {
  val held = items.associateBy { AssetRef.of(it) }.toMutableMap()

  /** The person edited the photo a minute later. */
  fun edit(ref: String) {
    held.computeIfPresent(ref) { _, item -> item.copy(modifiedSeconds = item.modifiedSeconds + 60) }
  }

  override suspend fun resolve(refs: Set<String>) = held.filterKeys { it in refs }

  override suspend fun refsIn(folders: Set<String>) = folders.flatMap { this.folders[it].orEmpty() }.toSet()
}

/** Trashes what it is told and records exactly which items each call named. */
class RecordingDeleter(
  private val answer: (List<MediaItem>) -> Set<String>? = { items -> items.map { AssetRef.of(it) }.toSet() },
) : LibraryDeleter {
  val calls = mutableListOf<List<MediaItem>>()

  override suspend fun trash(items: List<MediaItem>): Set<String> {
    calls += items
    return answer(items) ?: throw DeletionDeclined()
  }
}
