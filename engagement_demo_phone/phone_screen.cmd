@echo off
rem StudyRhythm: the phone's screen in a window on this PC (scrcpy 5.0.1, in _tools\scrcpy; nothing is installed on
rem the phone - scrcpy puts a small helper there over adb for as long as the window is open).
rem   phone_screen.cmd                 -> the phone on USB if it is plugged into this PC, else the phone at
rem                                       PHONE_IP:5555 (adb over the office network; PHONE_IP from .env here,
rem                                       else from ..\engagement_demo_pc\.env)
rem   phone_screen.cmd <serial>        -> another device, e.g. the USB serial that   adb devices   shows
rem A click in the window is a touch on the phone. Closing the window ends it.
rem The phone answers on 5555 only after   adb tcpip 5555   was given once over USB since its last restart.
rem
rem 2026-12-06: on this PC an adb server that adb starts by itself does not stay up - it is gone within two seconds
rem ("protocol fault (couldn't read status length): connection reset", and scrcpy then finds no device). So the
rem server is started here, on its own (adb nodaemon server, without a window), and adb and scrcpy (ADB=) both talk
rem to that one. It stays for the next time. This file's lines end in CR LF (cmd misreads a file with LF only once it holds Korean).
setlocal
chcp 65001 >nul
set "HERE=%~dp0"
set "ADB_MDNS=0"
set "ANDROID_USER_HOME=%HERE%_tools\home\.android"
set "ADB=%HERE%_tools\android-sdk\platform-tools\adb.exe"
set "SCRCPY=%HERE%_tools\scrcpy\scrcpy-win64-v5.0.1\scrcpy.exe"
rem (with only scrcpy fetched -  bash _tools/setup.sh scrcpy  - the adb is the one scrcpy brings)
if not exist "%ADB%" set "ADB=%HERE%_tools\scrcpy\scrcpy-win64-v5.0.1\adb.exe"
set "LAN="
set "DOTENV=%HERE%.env"
if not exist "%DOTENV%" set "DOTENV=%HERE%..\engagement_demo_pc\.env"
if exist "%DOTENV%" for /f "usebackq eol=# tokens=1,2 delims==# " %%a in ("%DOTENV%") do if /i "%%a"=="PHONE_IP" if not "%%b"=="" if /i not "%%b"=="xx.xxx.xxx.xxx" set "LAN=%%b:5555"
set "PHONE=%~1"
if not exist "%SCRCPY%" (
    echo scrcpy is not here: %SCRCPY%
    echo Git Bash:   bash _tools/setup.sh scrcpy
    pause
    exit /b 1
)

rem the adb server: the one that is listening already, else one started here
set "UP="
netstat -ano -p TCP | findstr /c:"127.0.0.1:5037 " | findstr /c:"LISTENING" >nul && set "UP=1"
if not defined UP powershell -NoProfile -Command "Start-Process -WindowStyle Hidden -FilePath $env:ADB -ArgumentList 'nodaemon','server'"
for /l %%i in (1,1,15) do if not defined UP (
    ping -n 2 127.0.0.1 >nul
    netstat -ano -p TCP | findstr /c:"127.0.0.1:5037 " | findstr /c:"LISTENING" >nul && set "UP=1"
)
if not defined UP (
    echo.
    echo adb를 시작하지 못했습니다: %ADB%
    pause
    exit /b 1
)

rem which phone: the one given, else the one on USB, else the one on the office network
if not defined PHONE for /f "skip=1 tokens=1,2" %%a in ('""%ADB%" devices"') do if "%%b"=="device" (
    echo %%a| findstr ":" >nul || set "PHONE=%%a"
)
if not defined PHONE set "PHONE=%LAN%"
set "FOUND=1"
echo %PHONE%| findstr ":" >nul && echo 폰을 찾는 중... %PHONE%
rem (a phone on the network that adb still lists as "offline" - its link broke - is let go first: adb connect would
rem only say "already connected", and scrcpy then fails with state=offline. Found: only once adb says "device".)
echo %PHONE%| findstr ":" >nul && ( "%ADB%" devices | findstr /b /c:"%PHONE%" | findstr /c:"offline" >nul && "%ADB%" disconnect %PHONE% >nul 2>&1 )
echo %PHONE%| findstr ":" >nul && ( "%ADB%" connect %PHONE% 2>&1 | findstr /c:"connected to" >nul || set "FOUND=" )
if defined FOUND ( "%ADB%" -s %PHONE% get-state 2>nul | findstr /b /c:"device" >nul || set "FOUND=" )
if not defined FOUND (
    echo.
    echo 폰이 보이지 않습니다. USB로 이 PC에 꽂거나, 허브의 랜이 잡힌 뒤 다시 실행하세요.
    echo 폰을 다시 켠 뒤라면 USB로 한 번 꽂고   adb tcpip 5555   가 필요합니다.
    pause
    exit /b 1
)

"%SCRCPY%" -s %PHONE% --no-audio --window-title "StudyRhythm phone" %2 %3 %4 %5
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" (
    echo.
    echo 폰 화면을 열지 못했거나 연결이 끊겼습니다. 위의 scrcpy 메시지를 보세요.
    pause
)
endlocal & exit /b %RESULT%
