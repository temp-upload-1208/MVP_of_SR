#!/usr/bin/env bash
# The build tools of the StudyRhythm Android app and a virtual phone, all inside this folder (_tools): nothing is
# installed into Windows, no PATH or environment variable of the PC is changed. Run with Git Bash:   bash _tools/setup.sh
#   jdk/            Eclipse Temurin JDK 17                                   (adoptium.net -> github.com)
#   gradle-8.9/     Gradle, to make the project's wrapper                    (services.gradle.org)
#   android-sdk/    Android command-line tools, platform 35, build-tools 35.0.0, platform-tools,
#                   the emulator and the Android 15 system image (x86_64)    (dl.google.com; the SDK licence is accepted here)
#   home/           the virtual phone (AVD "StudyRhythm_S24": 1080 x 2340, like a Galaxy S24) and adb's own files
#   scrcpy/         scrcpy 5.0.1, the real phone's screen in a window of this PC (phone_screen.cmd); it brings an adb
#                   of its own                                               (github.com/Genymobile/scrcpy, Apache-2.0)
# About 1.7 GB to download, 6 GB on the disk. To remove everything: delete the folder _tools.
#   bash _tools/setup.sh scrcpy     only scrcpy (11 MB): enough for phone_screen.cmd and adb_tcpip.cmd
set -euo pipefail
TOOLS="$(cd "$(dirname "$0")" && pwd -W 2>/dev/null || pwd)"
DL="$TOOLS/downloads"
SDK="$TOOLS/android-sdk"
mkdir -p "$DL"

fetch() {   # url, file, sha256 or sha1 (or "")
    bash "$TOOLS/fetch.sh" "$1" "$DL/$2"
    if [ -n "$3" ]; then
        local got
        if [ "${#3}" = 40 ]; then got="$(sha1sum "$DL/$2" | cut -d' ' -f1)"; else got="$(sha256sum "$DL/$2" | cut -d' ' -f1)"; fi
        [ "$got" = "$3" ] || { echo "checksum of $2 is $got, expected $3"; exit 1; }
        echo "checksum ok: $2"
    fi
}

unpack() {  # zip, the folder inside it, where that folder is to be
    [ -e "$3" ] && return 0
    rm -rf "$TOOLS/unpack.tmp" && mkdir -p "$TOOLS/unpack.tmp" "$(dirname "$3")"
    unzip -q "$DL/$1" -d "$TOOLS/unpack.tmp"
    mv "$TOOLS/unpack.tmp"/$2 "$3"
    rm -rf "$TOOLS/unpack.tmp"
    echo "unpacked $(basename "$3")"
}

# the phone's screen (the checksum is the one of the release's own SHA256SUMS.txt)
SCRCPY="scrcpy-win64-v5.0.1"
if [ ! -e "$TOOLS/scrcpy/$SCRCPY/scrcpy.exe" ]; then
    fetch "https://github.com/Genymobile/scrcpy/releases/download/v5.0.1/$SCRCPY.zip" \
          "$SCRCPY.zip" b12a2c4ee8be317422451fc7dcf8ee20a71b5ea7ef9ad73ddd825a25316227a5
    # (unzipped where it is to be - not by unpack(): moving the folder right after it is written was refused
    #  with "Permission denied" on this PC, 2026-12-08)
    rm -rf "$TOOLS/scrcpy/$SCRCPY" && mkdir -p "$TOOLS/scrcpy"
    unzip -q "$DL/$SCRCPY.zip" -d "$TOOLS/scrcpy"
    echo "unpacked $SCRCPY"
fi
if [ "${1:-}" = "scrcpy" ]; then
    echo "scrcpy is here: phone_screen.cmd"
    exit 0
fi

fetch "https://github.com/adoptium/temurin17-binaries/releases/download/jdk-17.0.21.1%2B2/OpenJDK17U-jdk_x64_windows_hotspot_17.0.21.1_2.zip" \
      jdk17.zip eafba0944f777abdc74d5aad16049c9b5a1275b6ce99e2939ba9f7f3e6f08c87
fetch "https://services.gradle.org/distributions/gradle-8.9-bin.zip" \
      gradle-8.9-bin.zip d725d707bfabd4dfdc958c624003b3c80accc03f7037b5122c4b1d0ef15cecab
fetch "https://dl.google.com/android/repository/commandlinetools-win-11076708_latest.zip" cmdline-tools.zip ""
fetch "https://dl.google.com/android/repository/emulator-windows_x64-16970787.zip" \
      emulator-windows.zip 7599293267e61ce67423f87848ff8219da09258b
fetch "https://dl.google.com/android/repository/sys-img/android/x86_64-35_r02.zip" \
      sysimg-35-default-x86_64.zip 2d857d170c0d1b827149565da34b3383e5306f7f

unpack jdk17.zip "jdk-*" "$TOOLS/jdk"
unpack gradle-8.9-bin.zip "gradle-8.9" "$TOOLS/gradle-8.9"
unpack cmdline-tools.zip "cmdline-tools" "$SDK/cmdline-tools/latest"

export JAVA_HOME="$TOOLS/jdk"
export ANDROID_SDK_ROOT="$SDK" ANDROID_HOME="$SDK"
export ANDROID_USER_HOME="$TOOLS/home/.android" ANDROID_AVD_HOME="$TOOLS/home/.android/avd"
mkdir -p "$ANDROID_AVD_HOME"
"$JAVA_HOME/bin/java.exe" -version 2>&1 | head -1
MANAGER="$SDK/cmdline-tools/latest/bin/sdkmanager.bat"
yes | "$MANAGER" --sdk_root="$SDK" --licenses > "$TOOLS/licenses.log" 2>&1 || true
tail -n 1 "$TOOLS/licenses.log"
"$MANAGER" --sdk_root="$SDK" "platform-tools" "platforms;android-35" "build-tools;35.0.0" 2>&1 | grep -v -E "^\[=* *\]" | tail -n 3 || true

# the emulator and the system image: unpacked by hand (their downloads are large; sdkmanager fetches over one connection)
unpack emulator-windows.zip "emulator" "$SDK/emulator"
unpack sysimg-35-default-x86_64.zip "x86_64" "$SDK/system-images/android-35/default/x86_64"

AVD="StudyRhythm_S24"
if [ ! -f "$ANDROID_AVD_HOME/$AVD.avd/config.ini" ]; then
    mkdir -p "$ANDROID_AVD_HOME/$AVD.avd"
    WHERE="$(cd "$ANDROID_AVD_HOME/$AVD.avd" && pwd -W | sed 's|/|\\|g')"
    printf 'avd.ini.encoding=UTF-8\npath=%s\npath.rel=avd\\%s.avd\ntarget=android-35\n' "$WHERE" "$AVD" > "$ANDROID_AVD_HOME/$AVD.ini"
    cat > "$ANDROID_AVD_HOME/$AVD.avd/config.ini" <<'EOF'
AvdId=StudyRhythm_S24
PlayStore.enabled=false
abi.type=x86_64
avd.ini.displayname=StudyRhythm S24
avd.ini.encoding=UTF-8
disk.dataPartition.size=4G
fastboot.forceColdBoot=no
fastboot.forceFastBoot=yes
hw.accelerometer=yes
hw.audioInput=no
hw.audioOutput=no
hw.battery=yes
hw.camera.back=none
hw.camera.front=none
hw.cpu.arch=x86_64
hw.cpu.ncore=1
hw.dPad=no
hw.gps=no
hw.gpu.enabled=yes
hw.gpu.mode=host
kernel.parameters=tsc=reliable clocksource=tsc
hw.keyboard=yes
hw.lcd.density=480
hw.lcd.height=2340
hw.lcd.width=1080
hw.mainKeys=no
hw.ramSize=4096
hw.sdCard=no
hw.sensors.orientation=yes
hw.sensors.proximity=no
hw.trackBall=no
image.sysdir.1=system-images\android-35\default\x86_64\
runtime.network.latency=none
runtime.network.speed=full
showDeviceFrame=no
skin.dynamic=yes
skin.name=1080x2340
skin.path=_no_skin
tag.display=Default
tag.id=default
vm.heapSize=256
EOF
    # One processor and the TSC clock: on this PC (WHPX) a phone with more processors, or on the HPET clock, has its
    # clock go wrong - the system watchdog kills the system before it has started, or windows are never drawn.
    echo "made the virtual phone $AVD"
fi
ls "$SDK"
"$SDK/emulator/emulator.exe" -accel-check 2>&1 | tail -n 3 || true
echo "setup done"
