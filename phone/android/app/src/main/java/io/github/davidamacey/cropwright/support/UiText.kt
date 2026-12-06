package io.github.davidamacey.cropwright.support

import androidx.annotation.PluralsRes
import androidx.annotation.StringRes
import androidx.compose.runtime.Composable
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource

/**
 * A sentence the screens show: the server's or the core's own words, as served ([Served]), or one of the app's
 * chrome words ([Res]; chapter 17 INTERFACE section 13, rule 4). The models hold these, so they are testable
 * without a Context.
 */
sealed interface UiText {
  data class Served(
    val text: String,
  ) : UiText

  data class Res(
    @StringRes val id: Int,
    val args: List<Any> = emptyList(),
  ) : UiText

  /** A count in words: the plural form of `id` for `count`; the count is its first argument. */
  data class Plural(
    @PluralsRes val id: Int,
    val count: Int,
  ) : UiText

  @Composable
  fun resolve(): String =
    when (this) {
      is Served -> text
      is Res -> stringResource(id, *args.toTypedArray())
      is Plural -> pluralStringResource(id, count, count)
    }
}
