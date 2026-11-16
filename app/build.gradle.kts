plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

// Eyes Lab: test app for Handloft's eye control (look = aim, wink = click, head tilt = scroll).
// Separate from Handloft on purpose: the hand-gesture app stays untouched.
android {
    namespace = "com.metavitae.eyeslab"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.metavitae.eyeslab"
        minSdk = 30
        targetSdk = 34
        versionCode = 1
        versionName = "0.1"
        ndk { abiFilters += listOf("arm64-v8a") }
    }
    // test-only key kept in the repo so each CI build installs over the last one
    signingConfigs {
        getByName("debug") {
            storeFile = file("eyeslab-debug.jks")
            storePassword = "android"; keyAlias = "eyeslab"; keyPassword = "android"
        }
    }
    buildTypes { getByName("debug") { signingConfig = signingConfigs.getByName("debug") } }
    androidResources { noCompress += listOf("task", "onnx", "data") }
    packaging { jniLibs { pickFirsts += "**/libc++_shared.so" } }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
}

dependencies {
    implementation("com.google.mediapipe:tasks-vision:0.10.14")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
    val camerax = "1.3.4"
    implementation("androidx.camera:camera-core:$camerax")
    implementation("androidx.camera:camera-camera2:$camerax")
    implementation("androidx.camera:camera-lifecycle:$camerax")
    implementation("androidx.activity:activity-ktx:1.9.0")
}
