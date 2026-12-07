import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.compose)
    alias(libs.plugins.kotlin.serialization)
    alias(libs.plugins.ksp)
}

android {
    namespace = "com.skinnova.app"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.skinnova.app"
        minSdk = 26
        targetSdk = 36
        versionCode = 3
        versionName = "0.3.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    // Two APKs (owner, 2026-12-07; architecture.md §2): arm64-v8a for phones, x86_64 for emulators and x86 tablets/Chromebooks.
    splits {
        abi {
            isEnable = true
            reset()
            include("arm64-v8a", "x86_64")
            isUniversalApk = false
        }
    }

    // offline: no INTERNET permission at all (verifiable privacy claim). online: adds one-time model download.
    flavorDimensions += "net"
    productFlavors {
        create("offline") { dimension = "net" }
        create("online") { dimension = "net"; applicationIdSuffix = ".online" }
    }

    signingConfigs {
        create("release") {
            val ks = System.getenv("SKINNOVA_KEYSTORE_PATH")
            if (ks != null && file(ks).exists()) {
                storeFile = file(ks)
                storePassword = System.getenv("SKINNOVA_KEYSTORE_PASSWORD")
                keyAlias = System.getenv("SKINNOVA_KEY_ALIAS") ?: "skinnova"
                keyPassword = System.getenv("SKINNOVA_KEY_PASSWORD")
            }
        }
    }
    buildTypes {
        // -Pskinnova.qa: a separate test copy (com.skinnova.app.qa) next to the real app, so tests that need an empty app
        // never touch a tester's history, spots, profile or PIN (scripts/device_tests.sh QA=1)
        debug { if (project.hasProperty("skinnova.qa")) applicationIdSuffix = ".qa" }
        release {
            isMinifyEnabled = false
            val rel = signingConfigs.getByName("release")
            signingConfig = if (rel.storeFile != null) rel else signingConfigs.getByName("debug")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    buildFeatures { compose = true; buildConfig = true }
    androidResources { noCompress += listOf("tflite") }   // memory-map the CV model from the APK
    testOptions { unitTests.isIncludeAndroidResources = true; unitTests.isReturnDefaultValues = true }
    // Shared fixtures (tests/fixtures) are read by JUnit straight from the repo — one oracle for Python + Kotlin.
    sourceSets["test"].resources.srcDirs("../../tests/fixtures")
}

kotlin { compilerOptions { jvmTarget.set(JvmTarget.JVM_17) } }

ksp { arg("room.schemaLocation", "$projectDir/schemas") }

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    implementation(libs.androidx.lifecycle.runtime.compose)
    implementation(libs.androidx.lifecycle.process)
    implementation(libs.androidx.biometric)
    // biometric 1.1.0 pulls fragment 1.2.5, whose FragmentActivity rejects the Activity Result API's request codes
    // ("Can only use lower 16 bits") — every picker / permission launch crashed (gallery, 2026-10-08 19:59)
    implementation(libs.androidx.fragment)
    implementation(libs.androidx.lifecycle.viewmodel.compose)
    implementation(libs.androidx.activity.compose)
    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.ui)
    implementation(libs.androidx.ui.graphics)
    implementation(libs.androidx.ui.tooling.preview)
    implementation(libs.androidx.material3)
    implementation(libs.androidx.navigation.compose)
    implementation(libs.kotlinx.serialization.json)
    implementation(libs.kotlinx.coroutines.android)
    implementation(libs.litertlm)
    implementation(libs.litert)
    implementation(libs.camerax.core)
    implementation(libs.camerax.camera2)
    implementation(libs.camerax.lifecycle)
    implementation(libs.camerax.view)
    implementation(libs.androidx.exifinterface)
    implementation(libs.opencv)
    implementation(libs.room.runtime)
    implementation(libs.room.ktx)
    ksp(libs.room.compiler)
    implementation(libs.work.runtime)
    debugImplementation(libs.androidx.ui.tooling)
    debugImplementation(libs.androidx.ui.test.manifest)

    testImplementation(libs.junit)
    testImplementation(libs.kotlinx.coroutines.test)
    androidTestImplementation(libs.androidx.junit)
    androidTestImplementation(libs.androidx.espresso.core)
    androidTestImplementation(libs.androidx.test.rules)   // GrantPermissionRule (A1 camera)
    androidTestImplementation(platform(libs.androidx.compose.bom))
    androidTestImplementation(libs.androidx.ui.test.junit4)
}
