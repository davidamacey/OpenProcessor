package io.github.davidamacey.cropwright.support

import android.content.Context
import android.content.Intent

/** A release build has no stub mode (see the debug source set): nothing an intent carries changes the app. */
@Suppress("UNUSED_PARAMETER")
fun stubEnvironment(
  context: Context,
  intent: Intent,
): LiveEnvironment? = null
