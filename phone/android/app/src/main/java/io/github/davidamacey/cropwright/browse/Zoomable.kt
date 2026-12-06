package io.github.davidamacey.cropwright.browse

import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculateCentroid
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.isSpecified
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.PointerEventPass
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.input.pointer.positionChanged
import androidx.compose.ui.layout.onSizeChanged

/**
 * Pinch to zoom, drag to move a zoomed picture, double tap to zoom in or out. A one-finger drag on a picture that
 * is not zoomed is left alone, so the pager around it still swipes to the next photo; a zoomed picture takes the
 * drag. https://developer.android.com/develop/ui/compose/touch-input/pointer-input/multi-touch
 */
fun Modifier.zoomable(state: ZoomState): Modifier =
  this
    .onSizeChanged {
      state.width = it.width.toFloat()
      state.height = it.height.toFloat()
    }.pointerInput(state) {
      detectTapGestures(
        onDoubleTap = { tap -> state.toggle(tap.x - size.width / 2f, tap.y - size.height / 2f) },
      )
    }.pointerInput(state) {
      awaitEachGesture {
        awaitFirstDown(requireUnconsumed = false)
        do {
          val event = awaitPointerEvent(PointerEventPass.Main)
          val pinching = event.changes.size > 1
          val centre = event.calculateCentroid(useCurrent = false)
          if ((pinching || state.zoomed) && centre.isSpecified) {
            val pan = event.calculatePan()
            state.transform(
              zoom = event.calculateZoom(),
              centroidX = centre.x - size.width / 2f,
              centroidY = centre.y - size.height / 2f,
              panX = pan.x,
              panY = pan.y,
            )
            event.changes.forEach { if (it.positionChanged()) it.consume() }
          }
        } while (event.changes.any { it.pressed })
      }
    }.graphicsLayer {
      scaleX = state.scale
      scaleY = state.scale
      translationX = state.offsetX
      translationY = state.offsetY
    }
