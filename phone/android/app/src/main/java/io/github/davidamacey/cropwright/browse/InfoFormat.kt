package io.github.davidamacey.cropwright.browse

import java.time.LocalDateTime
import java.time.format.DateTimeFormatter
import java.time.format.DateTimeParseException
import java.time.format.FormatStyle
import java.util.Locale

/** How the info sheet words what the core served that is a time. */
object InfoFormat {
  /** A capture time in the person's language; a time in a shape nobody promised is shown as it was served. */
  fun taken(
    served: String,
    locale: Locale,
  ): String =
    try {
      val time = LocalDateTime.from(DateTimeFormatter.ISO_DATE_TIME.parse(served))
      DateTimeFormatter.ofLocalizedDateTime(FormatStyle.MEDIUM).withLocale(locale).format(time)
    } catch (_: DateTimeParseException) {
      served
    }
}
