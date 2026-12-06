package io.github.davidamacey.cropwright.support

import java.io.File
import javax.xml.parsers.DocumentBuilderFactory
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.w3c.dom.Element

/** The trust rule of the app's connections, read from the files the platform reads. */
class NetworkSecurityConfigTest {
  private fun parse(path: String): Element {
    val file = File(path).takeIf { it.exists() } ?: File("app/$path")
    val builder = DocumentBuilderFactory.newInstance().newDocumentBuilder()
    return builder.parse(file).documentElement
  }

  private fun sources(section: Element): List<String> {
    val found = section.getElementsByTagName("certificates")
    return (0 until found.length).map { (found.item(it) as Element).getAttribute("src") }
  }

  private fun config(): Element = parse("src/main/res/xml/network_security_config.xml")

  private fun section(name: String): Element = config().getElementsByTagName(name).item(0) as Element

  @Test
  fun aReleaseBuildTrustsTheSystemAuthoritiesOnlyAndNeverClearText() {
    val base = section("base-config")
    assertEquals(listOf("system"), sources(base))
    assertEquals("false", base.getAttribute("cleartextTrafficPermitted"))
  }

  @Test
  fun aDebuggableBuildAlsoTrustsTheAuthoritiesAddedOnThePhone() {
    assertEquals(listOf("user"), sources(section("debug-overrides")))
  }

  @Test
  fun theManifestPointsAtTheConfig() {
    val application = parse("src/main/AndroidManifest.xml").getElementsByTagName("application").item(0) as Element
    assertTrue(application.getAttribute("android:networkSecurityConfig") == "@xml/network_security_config")
  }
}
