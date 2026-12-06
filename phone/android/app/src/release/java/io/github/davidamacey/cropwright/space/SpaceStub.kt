package io.github.davidamacey.cropwright.space

import android.content.Context

/** A release build has no stub mode (see the debug source set): nothing an intent carries changes the screens. */
@Suppress("UNUSED_PARAMETER")
fun stubSpacePage(context: Context): StubSpacePage? = null
