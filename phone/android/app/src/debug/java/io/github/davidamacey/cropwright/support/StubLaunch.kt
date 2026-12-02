package io.github.davidamacey.cropwright.support

import io.github.davidamacey.cropwright.core.StubScenario

/**
 * Stub mode: the app runs without a server and every screen can be shown in every state by intent extras
 * (chapter 17 INTERFACE section 13, rule 5). It exists in debug builds only: a release build has no way in, so
 * no other app can send these extras to a user's app.
 *
 *     adb shell am start -n io.github.davidamacey.cropwright/.MainActivity \
 *         --es stub full --es stub_stage libraries --es stub_start library --ef stub_delay 2 --ez reset true
 *
 *  - `stub` full | empty | refusing | offline: what the stubbed server does (the core's own scenarios)
 *  - `stub_stage` status | libraries | register: the step of the connect flow that refuses or is offline
 *  - `stub_start` connect | library | tabs: where the app starts (the state is seeded)
 *  - `stub_delay` seconds to hold each step, so its loading state can be seen
 *  - `reset` forget the device, the settings and the stored address first
 */
data class StubLaunch(
  val scenario: StubScenario,
  val stage: Stage,
  val start: Start,
  val delayMs: Long,
  val reset: Boolean,
) {
  enum class Stage { Status, Libraries, Register }

  enum class Start { Connect, Library, Tabs }

  companion object {
    const val SEEDED_SERVER = "https://stub.example.org"
    const val SEEDED_SECRET = "op_stub_0000_stub"
    const val SEEDED_LIBRARY = "family-photos"
    const val SEEDED_LIBRARY_NAME = "Family photos"

    fun parse(extras: Map<String, Any?>): StubLaunch? {
      val word = extras["stub"]?.toString() ?: return null
      return StubLaunch(
        scenario =
          StubScenario.entries.firstOrNull { it.name.equals(word, ignoreCase = true) } ?: StubScenario.FULL,
        stage =
          Stage.entries.firstOrNull { it.name.equals(extras["stub_stage"]?.toString(), true) } ?: Stage.Status,
        start =
          Start.entries.firstOrNull { it.name.equals(extras["stub_start"]?.toString(), true) } ?: Start.Connect,
        delayMs = ((extras["stub_delay"]?.toString()?.toDoubleOrNull() ?: 0.0) * MILLIS).toLong(),
        reset = extras["reset"]?.toString().toBoolean(),
      )
    }

    private const val MILLIS = 1000
  }
}
