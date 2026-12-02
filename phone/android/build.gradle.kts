// Plugins are declared once here and applied by the modules (version catalog: gradle/libs.versions.toml).
// AGP 9 has built-in Kotlin: the kotlin-android plugin is not used.
plugins {
  alias(libs.plugins.android.application) apply false
  alias(libs.plugins.android.library) apply false
  alias(libs.plugins.kotlin.compose) apply false
  alias(libs.plugins.kotlin.serialization) apply false
  alias(libs.plugins.ktlint) apply false
}

subprojects {
  apply(plugin = "org.jlleitschuh.gradle.ktlint")
  extensions.configure<org.jlleitschuh.gradle.ktlint.KtlintExtension> {
    version.set(rootProject.libs.versions.ktlint.get())
    android.set(true)
    // UniFFI's generated bindings are not ours to style.
    filter { exclude { it.file.path.contains("/generated/") } }
  }
}
