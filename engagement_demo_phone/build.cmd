@echo off
rem StudyRhythm Android app: build the debug APK with the tools in _tools (nothing of the PC is changed).
rem   build.cmd            -> StudyRhythm.apk in this folder, and a copy one folder up (where the PC program's exe is too:
rem                           the executables' place, 2026-12-08)
rem   build.cmd lean       -> StudyRhythm_lean.apk: the app without the problems (core/Edition.kt); StudyRhythm.apk stays
setlocal
set "HERE=%~dp0"
set "JAVA_HOME=%HERE%_tools\jdk"
set "ANDROID_HOME=%HERE%_tools\android-sdk"
set "ANDROID_SDK_ROOT=%HERE%_tools\android-sdk"
set "ANDROID_USER_HOME=%HERE%_tools\home\.android"
set "GRADLE_USER_HOME=%HERE%_tools\gradle-home"
if not exist "%JAVA_HOME%\bin\java.exe" (
    echo The build tools are not here yet: run   bash _tools/setup.sh   first.
    exit /b 1
)
set "OUT=StudyRhythm.apk"
set "MORE=%*"
if /i "%~1"=="lean" (
    set "OUT=StudyRhythm_lean.apk"
    set "MORE=-Pproblems=false"
)
pushd "%HERE%StudyRhythm"
call "%HERE%StudyRhythm\gradlew.bat" --no-daemon -q assembleDebug %MORE%
set "RESULT=%ERRORLEVEL%"
popd
if not "%RESULT%"=="0" exit /b %RESULT%
copy /y "%HERE%StudyRhythm\app\build\outputs\apk\debug\app-debug.apk" "%HERE%%OUT%" >nul
copy /y "%HERE%%OUT%" "%HERE%..\%OUT%" >nul
echo built %HERE%%OUT%  (and ..\%OUT%)
endlocal
