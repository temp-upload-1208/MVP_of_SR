@echo off
rem StudyRhythm on a virtual phone (Android 15, 1080 x 2340 like a Galaxy S24), on this PC.
rem   phone.cmd                      start the virtual phone, install the app and open it, looking for the glasses at
rem                                  the phone they are plugged into (the address of the PC program's settings)
rem   phone.cmd <address:port>       ... at another address
rem The virtual phone reaches the office network through this PC; it is not the glasses' phone, so the app is told the
rem address of that phone. Closing the virtual phone's window ends it.
setlocal
set "HERE=%~dp0"
set "ANDROID_HOME=%HERE%_tools\android-sdk"
set "ANDROID_SDK_ROOT=%HERE%_tools\android-sdk"
set "ANDROID_SDK_HOME=%HERE%_tools\home"
set "ANDROID_USER_HOME=%HERE%_tools\home\.android"
set "ANDROID_AVD_HOME=%HERE%_tools\home\.android\avd"
set "ADB=%ANDROID_HOME%\platform-tools\adb.exe"
set "PLACE=%~1"
rem (the glasses' phone: PHONE_IP from .env here, else from ..\engagement_demo_pc\.env)
set "DOTENV=%HERE%.env"
if not exist "%DOTENV%" set "DOTENV=%HERE%..\engagement_demo_pc\.env"
if "%PLACE%"=="" if exist "%DOTENV%" for /f "usebackq eol=# tokens=1,2 delims==# " %%a in ("%DOTENV%") do if /i "%%a"=="PHONE_IP" if not "%%b"=="" if /i not "%%b"=="xx.xxx.xxx.xxx" set "PLACE=%%b:8080"
if "%PLACE%"=="" (
    echo No address: give one, or put PHONE_IP in .env
    exit /b 1
)
if not exist "%HERE%StudyRhythm.apk" (
    echo StudyRhythm.apk is not built yet: run build.cmd first.
    exit /b 1
)
"%ADB%" start-server >nul 2>&1
"%ADB%" -s emulator-5554 get-state >nul 2>&1
rem (-gpu host: drawn by this PC's graphics card. The virtual phone has one processor and a kernel clock option, set in
rem  its config.ini - with more processors its clock goes wrong on this PC and it never finishes starting.)
if errorlevel 1 start "" "%ANDROID_HOME%\emulator\emulator.exe" -avd StudyRhythm_S24 -port 5554 -no-snapshot -no-boot-anim -gpu host
echo waiting for the virtual phone...
"%ADB%" -s emulator-5554 wait-for-device
:booting
for /f "delims=" %%v in ('"%ADB%" -s emulator-5554 shell getprop sys.boot_completed 2^>nul') do set "BOOTED=%%v"
if not "%BOOTED%"=="1" (
    ping -n 3 127.0.0.1 >nul
    goto booting
)
"%ADB%" -s emulator-5554 install -r "%HERE%StudyRhythm.apk"
"%ADB%" -s emulator-5554 shell am start -S -n com.studyrhythm.app/.MainActivity --es address %PLACE%
endlocal
