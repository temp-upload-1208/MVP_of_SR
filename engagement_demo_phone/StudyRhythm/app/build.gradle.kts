plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

// The servers' IPs, from .env (KEY=value lines; # starts a comment, on a line of its own or after the value):
// engagement_demo_phone/.env, else engagement_demo_pc/.env beside it. Never in the code; git holds only the blank form, whose
// x's (xx.xxx.xxx.xxx) are no value (2026-12-08).
val dotenv: Map<String, String> = listOf(File(rootDir, "../.env"), File(rootDir, "../../engagement_demo_pc/.env"))
    .firstOrNull { it.isFile }
    ?.readLines(Charsets.UTF_8)
    ?.map { it.trim().removePrefix("﻿") }
    ?.map { it.substringBefore("#").trim() }
    ?.filter { "=" in it }
    ?.associate { it.substringBefore("=").trim() to it.substringAfter("=").trim().trim('"', '\'') }
    ?: emptyMap()

fun ip(key: String): String = dotenv[key]?.takeIf { it.trim(' ', 'x', '.', ':', '-', '/').isNotEmpty() }
    ?: throw GradleException("$key has no value in .env (engagement_demo_phone/.env or engagement_demo_pc/.env; xx.xxx.xxx.xxx is the blank form)")

// The servers' SSH host keys, from the same .env ("kind key" as a known_hosts line holds after the address; several
// with ;) - what Remote.kt checks a server by. Not in the code either (2026-12-08).
fun keys(key: String): String = dotenv[key]?.takeIf { "AAAA" in it }
    ?: throw GradleException("$key has no value in .env: the server's SSH host key(s), `kind key` - what "
        + "`ssh-keyscan -p 8022 <server address>` prints after the address; several with ;")

android {
    namespace = "com.studyrhythm.app"
    compileSdk = 35
    buildToolsVersion = "35.0.0"

    defaultConfig {
        applicationId = "com.studyrhythm.app"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.1"
        // The edition (core/Edition.kt): with the problems unless the build is told -Pproblems=false (build.cmd lean)
        buildConfigField("boolean", "PROBLEMS", (project.findProperty("problems")?.toString() != "false").toString())
        // server3 (main) and server1 (backup): Remote.kt
        buildConfigField("String", "SERVER_MAIN_IP", "\"${ip("SERVER_MAIN_IP")}\"")
        buildConfigField("String", "SERVER_BACKUP_IP", "\"${ip("SERVER_BACKUP_IP")}\"")
        buildConfigField("String", "SERVER_MAIN_KEYS", "\"${keys("SERVER_MAIN_KEYS")}\"")
        buildConfigField("String", "SERVER_BACKUP_KEYS", "\"${keys("SERVER_BACKUP_KEYS")}\"")
    }
    buildFeatures {
        buildConfig = true
    }
    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    implementation("com.github.mwiede:jsch:2.28.9")        // SSH to the user's server3 (its OCR): Server.kt
    testImplementation("junit:junit:4.13.2")
}
