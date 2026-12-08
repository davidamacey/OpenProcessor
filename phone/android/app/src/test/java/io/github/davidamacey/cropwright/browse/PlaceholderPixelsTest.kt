package io.github.davidamacey.cropwright.browse

import io.github.davidamacey.cropwright.core.Placeholder
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class PlaceholderPixelsTest {
  @Test
  fun rgbaBytesBecomeArgbColoursWithTheBytesTreatedAsUnsigned() {
    val rgba = byteArrayOf(0xFF.toByte(), 0x80.toByte(), 0x01, 0xFF.toByte(), 0x00, 0x00, 0x00, 0x00)
    val colours = Placeholder(width = 2u, height = 1u, rgba = rgba).toArgb()
    assertArrayEquals(intArrayOf(0xFFFF8001.toInt(), 0x00000000), colours)
  }

  @Test
  fun aPlaceholderWhoseBytesDoNotFillItsSizeIsRefused() {
    assertThrows(IllegalArgumentException::class.java) {
      Placeholder(width = 2u, height = 2u, rgba = ByteArray(4)).toArgb()
    }
  }
}
