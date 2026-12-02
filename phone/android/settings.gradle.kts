// The Cropwright Android app (chapter 17). Modules: `app` (the Compose shell) and `core` (the phone core's
// UniFFI Kotlin bindings and the native libraries scripts/build_core.sh builds).
pluginManagement {
    repositories {
        google {
            content {
                includeGroupByRegex("com\\.android.*")
                includeGroupByRegex("com\\.google.*")
                includeGroupByRegex("androidx.*")
            }
        }
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google {
            content {
                includeGroupByRegex("com\\.android.*")
                includeGroupByRegex("com\\.google.*")
                includeGroupByRegex("androidx.*")
            }
        }
        mavenCentral()
        // The Kotlin component of rustls-platform-verifier, distributed as a Maven archive on GitHub
        // (https://github.com/rustls/rustls-platform-verifier#gradle-setup).
        maven {
            url = uri("https://github.com/rustls/rustls-platform-verifier/raw/maven-archive/android-release-support/maven/")
            content { includeGroup("org.rustls") }
        }
    }
}

rootProject.name = "cropwright-android"

include(":app", ":core")
