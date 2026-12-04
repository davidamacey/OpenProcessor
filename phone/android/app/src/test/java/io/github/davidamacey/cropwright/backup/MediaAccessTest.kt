package io.github.davidamacey.cropwright.backup

import android.Manifest
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class MediaAccessTest {
  private val android14 = 34
  private val android13 = 33
  private val android12 = 31

  @Test
  fun android14AsksForTheFourPermissionsTogether() {
    assertArrayEquals(
      arrayOf(
        Manifest.permission.READ_MEDIA_IMAGES,
        Manifest.permission.READ_MEDIA_VIDEO,
        Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED,
        Manifest.permission.ACCESS_MEDIA_LOCATION,
      ),
      MediaPermissions.toRequest(android14),
    )
  }

  @Test
  fun olderVersionsAskForWhatTheyHave() {
    assertArrayEquals(
      arrayOf(
        Manifest.permission.READ_MEDIA_IMAGES,
        Manifest.permission.READ_MEDIA_VIDEO,
        Manifest.permission.ACCESS_MEDIA_LOCATION,
      ),
      MediaPermissions.toRequest(android13),
    )
    assertArrayEquals(
      arrayOf(Manifest.permission.READ_EXTERNAL_STORAGE, Manifest.permission.ACCESS_MEDIA_LOCATION),
      MediaPermissions.toRequest(android12),
    )
  }

  @Test
  fun readingEverythingIsFullAccess() {
    val granted = setOf(Manifest.permission.READ_MEDIA_IMAGES, Manifest.permission.ACCESS_MEDIA_LOCATION)
    val access = MediaPermissions.access(android14, granted::contains)
    assertEquals(MediaAccess.Full, access.media)
    assertTrue(access.canBackUp)
  }

  @Test
  fun onlyTheSelectedPhotosPermissionIsPartialAccess() {
    val granted = setOf(Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED, Manifest.permission.ACCESS_MEDIA_LOCATION)
    val access = MediaPermissions.access(android14, granted::contains)
    assertEquals(MediaAccess.Partial, access.media)
    assertTrue(access.canBackUp)
  }

  @Test
  fun nothingGrantedIsDenied() {
    val access = MediaPermissions.access(android14) { false }
    assertEquals(MediaAccess.Denied, access.media)
    assertFalse(access.canBackUp)
  }

  @Test
  fun withoutThePlaceTagPermissionNothingIsBackedUpBecauseTheFilesWouldBeRedacted() {
    val granted = setOf(Manifest.permission.READ_MEDIA_IMAGES, Manifest.permission.READ_MEDIA_VIDEO)
    val access = MediaPermissions.access(android14, granted::contains)
    assertEquals(MediaAccess.Full, access.media)
    assertFalse(access.originals)
    assertFalse(access.canBackUp)
  }

  @Test
  fun android12ReadsWithTheOldStoragePermission() {
    val granted = setOf(Manifest.permission.READ_EXTERNAL_STORAGE, Manifest.permission.ACCESS_MEDIA_LOCATION)
    assertEquals(MediaAccess.Full, MediaPermissions.access(android12, granted::contains).media)
  }

  @Test
  fun theSelectedPhotosPermissionMeansNothingBeforeAndroid14() {
    val granted = setOf(Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED)
    assertEquals(MediaAccess.Denied, MediaPermissions.access(android13, granted::contains).media)
  }
}
