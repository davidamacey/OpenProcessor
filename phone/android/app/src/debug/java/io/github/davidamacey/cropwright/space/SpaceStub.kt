package io.github.davidamacey.cropwright.space

import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.core.DeletedAsset
import io.github.davidamacey.cropwright.core.HeldAsset
import io.github.davidamacey.cropwright.support.UiText

/**
 * Stub mode of the space and deleting screens (debug builds only, like the Backup tab's): one intent extra shows a
 * state without a phone library or a server.
 *
 *     adb shell am start -n io.github.davidamacey.cropwright/.MainActivity --es stub full --es stub_start tabs \
 *         --es stub_space checking|nothing|ready|deleting|done|declined|failed|access
 *         (or) --es stub_deleting loading|off|empty|both|done|failed
 */
fun stubSpacePage(context: Context): StubSpacePage? {
  var holder: Context? = context
  while (holder is ContextWrapper && holder !is Activity) holder = holder.baseContext
  val intent = (holder as? Activity)?.intent ?: return null
  intent.getStringExtra("stub_space")?.let { word -> stubSpace(word)?.let { return StubSpacePage.FreeUp(it) } }
  intent.getStringExtra("stub_deleting")?.let { word -> stubDeleting(word)?.let { return StubSpacePage.Deleting(it) } }
  return null
}

private const val GB = 1_000_000_000L

fun stubSpace(word: String): SpaceUiState? {
  val sizes = (1..297).associate { "ref$it" to 1_200_000L }
  val offer = SpaceOffer(sizes.keys.toList(), sizes, keptByFolder = 12, notProven = 3)
  val base = SpaceUiState(days = 30, keep = setOf("Pictures/Screenshots/"))
  return when (word) {
    "off" -> base.copy(phase = SpacePhase.Off)
    "checking" -> base.copy(phase = SpacePhase.Checking(1500))
    "nothing" -> base.copy(phase = SpacePhase.NothingToFree(notProven = 2))
    "ready" -> base.copy(phase = SpacePhase.Ready(offer))
    "deleting" -> base.copy(phase = SpacePhase.Deleting)
    "done" -> base.copy(phase = SpacePhase.Done(297, 3 * GB / 2, declined = false))
    "declined" -> base.copy(phase = SpacePhase.Done(500, 2 * GB, declined = true))
    "failed" -> base.copy(phase = SpacePhase.Failed(UiText.Served("The library did not answer.")))
    "access" -> base.copy(phase = SpacePhase.NeedsAccess)
    else -> null
  }
}

fun stubDeleting(word: String): DeleteSyncUiState? {
  val here = (1..14).map { DeletedAsset("here$it", "id$it", 1_700_000_000_000L, verified = true) }
  val there = (1..9).map { HeldAsset("there$it", 3_100_000UL, 1_690_000_000_000L) }
  val loaded = DeleteSyncUiState(load = DeleteSyncLoad.Loaded)
  return when (word) {
    "loading" -> {
      DeleteSyncUiState()
    }

    "off" -> {
      loaded
    }

    "empty" -> {
      loaded.copy(up = true, down = true)
    }

    "both" -> {
      loaded.copy(up = true, down = true, deletedHere = here, deletedThere = there)
    }

    "done" -> {
      loaded.copy(
        up = true,
        down = true,
        done = DeleteSyncDone(UiText.Plural(R.plurals.deleting_moved, 14), listOf("a")),
      )
    }

    "failed" -> {
      DeleteSyncUiState(load = DeleteSyncLoad.Failed(UiText.Served("The server did not answer.")))
    }

    else -> {
      null
    }
  }
}
