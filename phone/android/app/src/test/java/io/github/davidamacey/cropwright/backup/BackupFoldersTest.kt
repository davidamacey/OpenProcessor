package io.github.davidamacey.cropwright.backup

import androidx.datastore.preferences.core.PreferenceDataStoreFactory
import java.io.File
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Test

class BackupFoldersTest {
  private val scope = CoroutineScope(Dispatchers.IO + SupervisorJob())
  private val folder =
    File.createTempFile("folders", "").apply {
      delete()
      mkdirs()
    }

  private fun open() =
    BackupFolders(
      PreferenceDataStoreFactory.create(scope = scope) {
        File(folder, "backup.preferences_pb")
      },
    )

  @After
  fun tearDown() {
    scope.cancel()
    folder.deleteRecursively()
  }

  @Test
  fun noChoiceMeansEveryFolder() =
    runBlocking {
      val folders = open()
      assertEquals(FolderScope(), folders.current())
      assertEquals("", folders.current().fingerprint())
    }

  @Test
  fun theChosenFoldersAreKept() =
    runBlocking {
      val folders = open()
      folders.choose(setOf("DCIM/Camera/", "Pictures/Screenshots/"))
      assertEquals(FolderScope(setOf("DCIM/Camera/", "Pictures/Screenshots/")), folders.current())
    }

  @Test
  fun forgettingReturnsToEveryFolder() =
    runBlocking {
      val folders = open()
      folders.choose(setOf("DCIM/Camera/"))
      folders.forget()
      assertEquals(FolderScope(), folders.current())
    }
}
