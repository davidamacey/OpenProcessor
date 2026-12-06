package io.github.davidamacey.cropwright.support

import java.io.File
import javax.xml.parsers.DocumentBuilderFactory
import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin
import kotlin.math.sqrt
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.w3c.dom.Element

/**
 * The launcher icon is an adaptive icon in the shape the Android docs ask for: a background, a foreground and a
 * monochrome layer, each 108 dp, with everything that matters inside the 66 dp circle no launcher mask cuts.
 * https://developer.android.com/develop/ui/views/launch/icon_design_adaptive
 */
class LauncherIconTest {
  private fun parse(path: String): Element {
    val file = File(path).takeIf { it.exists() } ?: File("app/$path")
    return DocumentBuilderFactory
      .newInstance()
      .newDocumentBuilder()
      .parse(file)
      .documentElement
  }

  private fun res(path: String) = parse("src/main/res/$path")

  private fun layer(name: String): String {
    val element = res("mipmap-anydpi/ic_launcher.xml").getElementsByTagName(name).item(0) as Element
    return element.getAttribute("android:drawable").substringAfter('/')
  }

  @Test
  fun theManifestUsesTheAdaptiveIcon() {
    val application = parse("src/main/AndroidManifest.xml").getElementsByTagName("application").item(0) as Element
    assertEquals("@mipmap/ic_launcher", application.getAttribute("android:icon"))
    assertEquals("adaptive-icon", res("mipmap-anydpi/ic_launcher.xml").tagName)
  }

  @Test
  fun theIconHasABackgroundAForegroundAndAMonochromeLayerForThemedIcons() {
    listOf("background", "foreground", "monochrome").forEach {
      assertTrue("no $it layer", layer(it).isNotEmpty())
    }
  }

  @Test
  fun everyLayerIsOneHundredAndEightDp() {
    listOf("ic_launcher_foreground", "ic_launcher_monochrome").forEach { name ->
      val vector = res("drawable/$name.xml")
      assertEquals(name, "108dp", vector.getAttribute("android:width"))
      assertEquals(name, "108dp", vector.getAttribute("android:height"))
      assertEquals(name, "108", vector.getAttribute("android:viewportWidth"))
      assertEquals(name, "108", vector.getAttribute("android:viewportHeight"))
    }
  }

  @Test
  fun theArtworkOfEveryLayerStaysInsideTheSafeZone() {
    listOf("foreground", "monochrome").forEach { name ->
      val reach = farthestReach(res("drawable/${layer(name)}.xml"))
      assertTrue("$name reaches $reach dp from the centre; the safe zone is $SAFE_RADIUS", reach <= SAFE_RADIUS)
      assertTrue("$name is drawn too small to read: $reach dp", reach >= MIN_REACH)
    }
  }

  private fun number(
    element: Element,
    name: String,
    default: Double,
  ) = element.getAttribute("android:$name").toDoubleOrNull() ?: default

  /** The distance of the artwork's farthest point (stroke included) from the middle of the 108 dp square. */
  private fun farthestReach(vector: Element): Double {
    val group = vector.getElementsByTagName("group").item(0) as Element
    val scaleX = number(group, "scaleX", 1.0)
    val scaleY = number(group, "scaleY", 1.0)
    val moveX = number(group, "translateX", 0.0)
    val moveY = number(group, "translateY", 0.0)
    val paths = group.getElementsByTagName("path")
    return (0 until paths.length).maxOf { index ->
      val path = paths.item(index) as Element
      val stroke = path.getAttribute("android:strokeWidth").toDoubleOrNull()?.div(2) ?: 0.0
      outline(path.getAttribute("android:pathData")).maxOf { (x, y) ->
        hypot(scaleX * x + moveX - CENTRE, scaleY * y + moveY - CENTRE) + stroke * maxOf(scaleX, scaleY)
      }
    }
  }

  /** The points of a path of lines and circular arcs, the arcs sampled; enough for the icon's rounded squares. */
  private fun outline(data: String): List<Pair<Double, Double>> {
    val tokens = Regex("[A-Za-z]|-?\\d+(?:\\.\\d+)?").findAll(data).map { it.value }.toList()
    val points = mutableListOf<Pair<Double, Double>>()
    var at = 0
    var x = 0.0
    var y = 0.0
    var command = 'M'

    fun next() = tokens[at++].toDouble()
    while (at < tokens.size) {
      if (tokens[at][0].isLetter()) command = tokens[at++][0]
      val relative = command.isLowerCase()
      val fromX = if (relative) x else 0.0
      val fromY = if (relative) y else 0.0
      when (command.uppercaseChar()) {
        'M', 'L' -> {
          x = fromX + next()
          y = fromY + next()
          points += x to y
        }

        'H' -> {
          x = fromX + next()
          points += x to y
        }

        'V' -> {
          y = fromY + next()
          points += x to y
        }

        'A' -> {
          val radius = next()
          next()
          next()
          val large = next() == 1.0
          val sweep = next() == 1.0
          val endX = fromX + next()
          val endY = fromY + next()
          points += arc(x, y, endX, endY, radius, large, sweep)
          x = endX
          y = endY
        }

        'Z' -> {}

        else -> {
          error("path command $command is not handled")
        }
      }
    }
    return points
  }

  /** Points along the circular arc of [radius] from one point to another (the SVG endpoint form). */
  private fun arc(
    startX: Double,
    startY: Double,
    endX: Double,
    endY: Double,
    radius: Double,
    large: Boolean,
    sweep: Boolean,
  ): List<Pair<Double, Double>> {
    val dx = endX - startX
    val dy = endY - startY
    val chord = hypot(dx, dy)
    val height = sqrt(radius * radius - chord * chord / 4)
    val side = if (sweep != large) 1.0 else -1.0
    val centreX = (startX + endX) / 2 + side * height * (-dy / chord)
    val centreY = (startY + endY) / 2 + side * height * (dx / chord)
    val from = atan2(startY - centreY, startX - centreX)
    var to = atan2(endY - centreY, endX - centreX)
    if (sweep && to < from) to += 2 * PI
    if (!sweep && to > from) to -= 2 * PI
    return (0..ARC_STEPS).map {
      val angle = from + (to - from) * it / ARC_STEPS
      (centreX + radius * cos(angle)) to (centreY + radius * sin(angle))
    }
  }

  private companion object {
    const val CENTRE = 54.0
    const val SAFE_RADIUS = 33.0
    const val MIN_REACH = 20.0
    const val ARC_STEPS = 16
  }
}
