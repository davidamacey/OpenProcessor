plugins {
  alias(libs.plugins.android.application)
  alias(libs.plugins.kotlin.compose)
  alias(libs.plugins.kotlin.serialization)
}

// The version people see is the one number kept by hand; Play's versionCode is derived from it, so a release can
// never go out with a code that is not above the last: major * 1_000_000 + minor * 10_000 + patch * 100 + build.
// `build` (0..99) is for a second upload of the same version: pass -PbuildNumber=N (a CI run, or Fastlane's
// build_number option). https://developer.android.com/studio/publish/versioning
val appVersionName = "0.1.0"
val appBuildNumber = (findProperty("buildNumber") as String?)?.toInt() ?: 0
val appVersionCode: Int =
  appVersionName.split(".").map(String::toInt).let { (major, minor, patch) ->
    require(listOf(minor, patch, appBuildNumber).all { it in 0..99 }) {
      "minor, patch and buildNumber must each be 0..99 (version $appVersionName, build $appBuildNumber)"
    }
    major * 1_000_000 + minor * 10_000 + patch * 100 + appBuildNumber
  }

tasks.register("printVersionCode") {
  val code = appVersionCode
  doLast { println(code) }
}

android {
  namespace = "io.github.davidamacey.cropwright"
  compileSdk {
    version = release(37) { minorApiLevel = 1 }
  }

  defaultConfig {
    applicationId = "io.github.davidamacey.cropwright"
    minSdk = 30
    targetSdk = 36
    versionCode = appVersionCode
    versionName = appVersionName
    testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
  }

  buildFeatures {
    compose = true
    buildConfig = true
  }

  buildTypes {
    release {
      isMinifyEnabled = true
      isShrinkResources = true
      proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
    }
  }

  compileOptions {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
  }

  lint {
    warningsAsErrors = true
    abortOnError = true
    checkDependencies = true
    // The pins are the chapter 17 INTERFACE's: target 36 until the app handles API 37's local-network permission,
    // and the Gradle and AGP versions its change note names.
    disable += setOf("OldTargetApi", "AndroidGradlePluginVersion", "GradleDependency", "NewerVersionAvailable")
  }

  testOptions {
    // The instrumented tests run on this emulator, made and removed by Gradle (scripts/test.sh --device on the Mac).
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
    // One suite for every screen state: @PreviewTest functions in src/screenshotTest render on the JVM.
    screenshotTests.create("screenshotTest") {
      engineVersion = libs.versions.screenshotEngine.get()
      targetVariants.add("debug")

      dependencies {
        implementation(libs.screenshot.validation.api)
      }
    }
  }
}

// The JVM tests that open the real core against its stub server load the Linux build of the library
// (`scripts/build_core.sh --host`) through JNA.
tasks.withType<Test>().configureEach {
  // The screenshot suite renders every screen state at six sizes in one JVM; the default heap runs out.
  maxHeapSize = "3g"
  systemProperty(
    "jna.library.path",
    rootProject.layout.projectDirectory
      .dir("core/generated/host")
      .asFile.path,
  )
}

kotlin {
  compilerOptions {
    allWarningsAsErrors.set(true)
    jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
  }
}

dependencies {
  implementation(project(":core"))

  implementation(platform(libs.androidx.compose.bom))
  implementation(libs.androidx.compose.ui)
  implementation(libs.androidx.compose.ui.graphics)
  implementation(libs.androidx.compose.ui.tooling.preview)
  implementation(libs.androidx.compose.material3)
  implementation(libs.androidx.compose.material3.adaptive.navigation.suite)
  implementation(libs.androidx.core.ktx)
  implementation(libs.androidx.activity.compose)
  implementation(libs.androidx.lifecycle.viewmodel.compose)
  implementation(libs.androidx.lifecycle.runtime.compose)
  implementation(libs.androidx.navigation.compose)
  implementation(libs.kotlinx.serialization.json)
  implementation(libs.kotlinx.coroutines.android)
  implementation(libs.androidx.datastore.preferences)
  // CoroutineWorker is in the main artifact since 2.9.0 (work-runtime-ktx is empty); needs minSdk 24, compileSdk 33.
  implementation(libs.androidx.work.runtime)
  implementation(libs.androidx.browser)
  implementation(libs.androidx.camera.camera2)
  implementation(libs.androidx.camera.view)
  implementation(libs.androidx.camera.mlkit.vision)
  implementation(libs.mlkit.barcode.scanning)
  // The standard Android player, for a video's original and a Live Photo's motion clip (Apache-2.0).
  implementation(libs.androidx.media3.exoplayer)
  implementation(libs.androidx.media3.ui)

  debugImplementation(libs.androidx.compose.ui.tooling)
  debugImplementation(libs.androidx.compose.ui.test.manifest)

  testImplementation(libs.junit)
  testImplementation(libs.kotlinx.coroutines.test)
  testImplementation(libs.mockk)
  // The plain JAR carries the desktop `jnidispatch` the AAR does not (the JVM tests open the real core's stub).
  testImplementation(libs.jna)

  androidTestImplementation(platform(libs.androidx.compose.bom))
  androidTestImplementation(libs.androidx.compose.ui.test.junit4)
  androidTestImplementation(libs.androidx.compose.ui.test.junit4.accessibility)
  androidTestImplementation(libs.androidx.test.core)
  androidTestImplementation(libs.kotlinx.coroutines.core)
  androidTestImplementation(libs.androidx.test.ext.junit)
  androidTestImplementation(libs.androidx.test.runner)
}
