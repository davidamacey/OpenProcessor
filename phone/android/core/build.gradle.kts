// The core module: the Rust phone core as a library (phone/android/scripts/build_core.sh puts the
// `.so` per ABI in src/main/jniLibs and the UniFFI Kotlin bindings in generated/kotlin) and the
// Android pieces it needs. The app depends on this module and nothing else of the core.
//
// Docs read: UniFFI's Kotlin Gradle integration (JNA as the AAR, kotlinx-coroutines)
// https://mozilla.github.io/uniffi-rs/latest/kotlin/gradle.html ; the platform verifier's Gradle
// setup https://github.com/rustls/rustls-platform-verifier#gradle-setup ; the 16 KB page rule
// https://developer.android.com/guide/practices/page-sizes (NDK r28 aligns by default).

plugins {
  alias(libs.plugins.android.library)
}

abstract class RustlsVersion : ValueSource<String, RustlsVersion.Params> {
  interface Params : ValueSourceParameters {
    val lockFile: RegularFileProperty
  }

  override fun obtain(): String {
    val lines = parameters.lockFile.get().asFile.readLines()
    val name = lines.indexOfFirst { it.trim() == "name = \"$CRATE\"" }
    require(name >= 0) { "$CRATE not found in Cargo.lock" }
    return lines
      .drop(name + 1)
      .first { it.trimStart().startsWith("version = ") }
      .substringAfter('"')
      .substringBefore('"')
  }

  companion object {
    const val CRATE = "rustls-platform-verifier-android"
  }
}

// The Kotlin half of the platform certificate verifier must be exactly the version of the Rust crate.
val rustlsPlatformVerifierVersion =
  providers.of(RustlsVersion::class.java) {
    parameters.lockFile.set(layout.projectDirectory.file("../../../engine/Cargo.lock"))
  }

configurations.configureEach {
  resolutionStrategy.eachDependency {
    if (requested.group == "org.rustls" && requested.name == "rustls-platform-verifier") {
      useVersion(rustlsPlatformVerifierVersion.get())
      because("the native component must be the version of the Rust crate")
    }
  }
}

android {
  namespace = "io.github.davidamacey.cropwright.core"
  compileSdk = 36
  ndkVersion = "28.2.13676358"

  defaultConfig {
    minSdk = 30
    // The Proguard rule the platform verifier asks for travels with the library.
    consumerProguardFiles("consumer-rules.pro")
    ndk { abiFilters += listOf("arm64-v8a", "x86_64") }
    testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
  }

  sourceSets.getByName("main") { kotlin.directories.add("generated/kotlin") }

  testOptions {
    unitTests.isReturnDefaultValues = true
    // The instrumented tests of the core run on the same emulator as the app's (scripts/test.sh --device).
    // https://developer.android.com/studio/test/gradle-managed-devices
    managedDevices {
      localDevices {
        create("pixel6api36") {
          device = "Pixel 6"
          apiLevel = 36
          systemImageSource = "google"
        }
      }
    }
  }
}

// The JVM unit tests call the Linux build of the core (`build_core.sh --host`) through JNA.
tasks.withType<Test>().configureEach {
  val hostLibrary = layout.projectDirectory.dir("generated/host")
  systemProperty("jna.library.path", hostLibrary.asFile.path)
  // The library is an input: a run after it was removed or rebuilt must not be taken from the up-to-date check.
  inputs.files(fileTree(hostLibrary)).withPropertyName("hostCoreLibrary").withPathSensitivity(PathSensitivity.RELATIVE)
}

dependencies {
  // UniFFI's generated code loads the library through JNA; the AAR carries `jnidispatch` per ABI.
  implementation(libs.jna) { artifact { type = "aar" } }
  implementation(libs.kotlinx.coroutines.core)
  // A Rust crate with a Kotlin component, resolved from the crate's version in Cargo.lock.
  implementation(libs.rustls.platform.verifier)

  testImplementation(libs.junit)
  testImplementation(libs.kotlinx.coroutines.test)
  // The plain JAR carries the desktop `jnidispatch` the AAR does not.
  testImplementation(libs.jna)

  androidTestImplementation(libs.androidx.test.core)
  androidTestImplementation(libs.androidx.test.ext.junit)
  androidTestImplementation(libs.androidx.test.runner)
  androidTestImplementation(libs.kotlinx.coroutines.core)
}
