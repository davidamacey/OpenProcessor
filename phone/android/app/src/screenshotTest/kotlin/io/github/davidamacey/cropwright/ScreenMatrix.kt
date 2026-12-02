package io.github.davidamacey.cropwright

import androidx.compose.ui.tooling.preview.Preview

/**
 * The widths and font scales every screen is shown at (chapter 17 INTERFACE section 13, rule 2): 360, 411 and
 * 600 dp wide, at the default font scale and at 200 percent.
 */
@Preview(name = "360dp", widthDp = 360, heightDp = 780, fontScale = 1.0f, showBackground = true)
@Preview(name = "360dp-200", widthDp = 360, heightDp = 780, fontScale = 2.0f, showBackground = true)
@Preview(name = "411dp", widthDp = 411, heightDp = 860, fontScale = 1.0f, showBackground = true)
@Preview(name = "411dp-200", widthDp = 411, heightDp = 860, fontScale = 2.0f, showBackground = true)
@Preview(name = "600dp", widthDp = 600, heightDp = 960, fontScale = 1.0f, showBackground = true)
@Preview(name = "600dp-200", widthDp = 600, heightDp = 960, fontScale = 2.0f, showBackground = true)
annotation class ScreenMatrix

/** The same sizes for a screen that scrolls: the canvas is tall enough to show all of it. */
@Preview(name = "360dp", widthDp = 360, heightDp = 1500, fontScale = 1.0f, showBackground = true)
@Preview(name = "360dp-200", widthDp = 360, heightDp = 2800, fontScale = 2.0f, showBackground = true)
@Preview(name = "411dp", widthDp = 411, heightDp = 1500, fontScale = 1.0f, showBackground = true)
@Preview(name = "411dp-200", widthDp = 411, heightDp = 2600, fontScale = 2.0f, showBackground = true)
@Preview(name = "600dp", widthDp = 600, heightDp = 1300, fontScale = 1.0f, showBackground = true)
@Preview(name = "600dp-200", widthDp = 600, heightDp = 2200, fontScale = 2.0f, showBackground = true)
annotation class TallScreenMatrix
