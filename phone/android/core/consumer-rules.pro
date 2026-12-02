# rustls-platform-verifier calls this component through JNI, which Proguard cannot see
# (https://github.com/rustls/rustls-platform-verifier#proguard).
-keep, includedescriptorclasses class org.rustls.platformverifier.** { *; }
# JNA reaches the generated bindings' callbacks and structures by reflection.
-keep class com.sun.jna.** { *; }
-keep class io.github.davidamacey.cropwright.core.** { *; }
-dontwarn java.awt.*
