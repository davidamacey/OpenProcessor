package io.github.davidamacey.cropwright.browse

import android.graphics.Bitmap
import android.graphics.ImageDecoder
import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.core.BrowseInterface
import io.github.davidamacey.cropwright.core.CacheInterface
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.core.PictureKind
import io.github.davidamacey.cropwright.core.Placeholder
import io.github.davidamacey.cropwright.core.decodeThumbhash
import io.github.davidamacey.cropwright.support.UiText
import io.github.davidamacey.cropwright.ui.root.AppModel
import java.io.File
import java.io.IOException
import kotlin.math.roundToInt
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withPermit
import kotlinx.coroutines.withContext

/** What asking for a picture came to. */
sealed interface Picture<out T> {
  data class Ready<out T>(
    val image: T,
  ) : Picture<T>

  /** The store no longer holds the photo (or the server withholds it): there is nothing to show. */
  data object Withdrawn : Picture<Nothing>

  data class Failed(
    val sentence: UiText,
  ) : Picture<Nothing>
}

typealias PictureLoader = ImageLoader<Bitmap>

/**
 * Pictures for the screens: the core's cache gives a photo's file (the core fetches it through the phone media
 * routes on a miss), the loader decodes it and keeps the newest decoded ones in memory within [maxBytes]. A photo
 * is asked for only while the store still holds it, and at most [DECODE_PARALLEL] are in flight, so a fast scroll
 * cannot queue the whole library.
 */
class ImageLoader<T : Any>(
  private val browse: BrowseInterface,
  private val cache: CacheInterface,
  private val newCancel: () -> CancelToken,
  private val io: CoroutineDispatcher,
  private val decode: (path: String, maxSide: Int) -> T?,
  private val weigh: (T) -> Int,
  private val maxBytes: Int,
  private val placeholder: (thumbhash: String) -> T?,
) {
  private data class Key(
    val imageId: String,
    val kind: PictureKind,
  )

  private val memory = LinkedHashMap<Key, T>(INITIAL_CAPACITY, LOAD_FACTOR, true)
  private var held = 0
  private val gate = Semaphore(DECODE_PARALLEL)
  private val placeholders =
    object : LinkedHashMap<String, T?>(INITIAL_CAPACITY, LOAD_FACTOR, true) {
      override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, T?>?) = size > MAX_PLACEHOLDERS
    }

  fun cached(
    imageId: String,
    kind: PictureKind,
  ): T? = synchronized(memory) { memory[Key(imageId, kind)] }

  /** The tile's first picture: the ThumbHash the feed carried, decoded by the core. */
  fun placeholderFor(thumbhash: String): T? =
    synchronized(placeholders) { placeholders.getOrPut(thumbhash) { placeholder(thumbhash) } }

  suspend fun load(
    imageId: String,
    kind: PictureKind,
  ): Picture<T> {
    cached(imageId, kind)?.let { return Picture.Ready(it) }
    return try {
      withContext(io) {
        gate.withPermit {
          if (browse.photo(imageId) == null) {
            Picture.Withdrawn
          } else {
            val path = withCancelToken(newCancel) { cache.picture(imageId, kind, it) }
            open(path, if (kind == PictureKind.THUMBNAIL) THUMBNAIL_SIDE else PREVIEW_SIDE)
              ?.also { keep(Key(imageId, kind), it) }
              ?.let { Picture.Ready(it) }
              ?: Picture.Failed(UiText.Res(R.string.picture_unreadable))
          }
        }
      }
    } catch (gone: PhoneException.Gone) {
      forget(listOf(gone.imageId))
      Picture.Withdrawn
    } catch (refused: PhoneException.Refused) {
      if (refused.code == WITHHELD) {
        forget(listOf(imageId))
        Picture.Withdrawn
      } else {
        Picture.Failed(AppModel.sentence(refused))
      }
    } catch (error: PhoneException) {
      Picture.Failed(AppModel.sentence(error))
    }
  }

  /** A file the core produced (an original), decoded within the same bounds. */
  suspend fun open(
    path: String,
    maxSide: Int = ORIGINAL_SIDE,
  ): T? = withContext(io) { decode(path, maxSide) }

  fun forget(imageIds: Collection<String>) {
    synchronized(memory) {
      val gone = memory.keys.filter { it.imageId in imageIds }
      gone.forEach { memory.remove(it)?.let { image -> held -= weigh(image) } }
    }
  }

  private fun keep(
    key: Key,
    image: T,
  ) {
    synchronized(memory) {
      memory.remove(key)?.let { held -= weigh(it) }
      memory[key] = image
      held += weigh(image)
      val oldest = memory.entries.iterator()
      while (held > maxBytes && oldest.hasNext()) {
        val entry = oldest.next()
        if (entry.key != key) {
          held -= weigh(entry.value)
          oldest.remove()
        }
      }
    }
  }

  companion object {
    const val DECODE_PARALLEL = 4
    const val THUMBNAIL_SIDE = 384
    const val PREVIEW_SIDE = 2048
    const val ORIGINAL_SIDE = 4096
    private const val WITHHELD = "photo_withheld"
    private const val INITIAL_CAPACITY = 64
    private const val LOAD_FACTOR = 0.75f
    private const val MAX_PLACEHOLDERS = 512
    private const val MEMORY_SHARE = 8

    /** The loader of the app: the platform's [ImageDecoder] and a memory budget of an eighth of the app's heap. */
    fun forAndroid(hub: BrowseHub): PictureLoader =
      ImageLoader(
        browse = hub.browse,
        cache = hub.cache,
        newCancel = hub.newCancel,
        io = hub.io,
        decode = ::decodeFile,
        weigh = { it.allocationByteCount },
        maxBytes = (Runtime.getRuntime().maxMemory() / MEMORY_SHARE).toInt(),
        placeholder = { hash ->
          try {
            decodeThumbhash(hash).toBitmap()
          } catch (_: PhoneException) {
            null
          } catch (_: IllegalArgumentException) {
            null
          }
        },
      )
  }
}

/**
 * The picture at [path] no larger than [maxSide] on its longer side. From Android 14 an Ultra HDR file keeps its
 * gain map on the bitmap, which the window shows in HDR colour mode.
 * https://developer.android.com/reference/android/graphics/ImageDecoder
 */
private fun decodeFile(
  path: String,
  maxSide: Int,
): Bitmap? =
  try {
    ImageDecoder.decodeBitmap(ImageDecoder.createSource(File(path))) { decoder, info, _ ->
      val longest = maxOf(info.size.width, info.size.height)
      if (longest > maxSide) {
        val scale = maxSide.toFloat() / longest
        decoder.setTargetSize(
          maxOf(1, (info.size.width * scale).roundToInt()),
          maxOf(1, (info.size.height * scale).roundToInt()),
        )
      }
    }
  } catch (_: IOException) {
    null
  }

/** The pixels as the colours a [Bitmap] is made from: ARGB, the bytes read as unsigned. */
fun Placeholder.toArgb(): IntArray {
  require(rgba.size == width.toInt() * height.toInt() * BYTES_PER_PIXEL) {
    "the placeholder's bytes do not fill its size"
  }
  return IntArray(rgba.size / BYTES_PER_PIXEL) { pixel ->
    val at = pixel * BYTES_PER_PIXEL
    val r = rgba[at].toInt() and BYTE
    val g = rgba[at + 1].toInt() and BYTE
    val b = rgba[at + 2].toInt() and BYTE
    val a = rgba[at + 3].toInt() and BYTE
    (a shl ALPHA_SHIFT) or (r shl RED_SHIFT) or (g shl GREEN_SHIFT) or b
  }
}

private fun Placeholder.toBitmap(): Bitmap =
  Bitmap.createBitmap(toArgb(), width.toInt(), height.toInt(), Bitmap.Config.ARGB_8888)

private const val BYTES_PER_PIXEL = 4
private const val BYTE = 0xFF
private const val ALPHA_SHIFT = 24
private const val RED_SHIFT = 16
private const val GREEN_SHIFT = 8
