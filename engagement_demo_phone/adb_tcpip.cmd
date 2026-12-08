@echo off
rem StudyRhythm: open adb over the network on the glasses' phone (adb tcpip 5555), so that an install and the phone's
rem screen (phone_screen.cmd) work without the USB cable. The phone forgets this at every restart - run it again then.
rem   adb_tcpip.cmd            -> a phone on USB: opens port 5555 on it and checks that it took.
rem                               No phone on USB: asks the phone at PHONE_IP:5555 and says whether it answers
rem                               (PHONE_IP from .env here, else from ..\engagement_demo_pc\.env) - the check to run after
rem                               the phone went back to the hub.
rem   adb_tcpip.cmd <serial>   -> that USB device, when more than one is plugged in (adb devices shows the serials)
rem The phone needs USB debugging on, and this PC allowed on its screen the first time.
rem No address is written in this file. The adb server is started as in phone_screen.cmd (adb nodaemon server - on
rem this PC the one adb starts by itself does not stay up). adb: the SDK's in _tools\ here, else the one scrcpy brings
rem (bash _tools/setup.sh scrcpy), else the one on PATH.
rem This file's lines end in CR LF (cmd misreads a file with LF only once it holds Korean).
setlocal
chcp 65001 >nul
set "HERE=%~dp0"
set "ADB_MDNS=0"
set "PORT=5555"
set "RESULT=1"
set "ADB=%HERE%_tools\android-sdk\platform-tools\adb.exe"
if not exist "%ADB%" set "ADB=%HERE%_tools\scrcpy\scrcpy-win64-v5.0.1\adb.exe"
if exist "%ADB%" set "ANDROID_USER_HOME=%HERE%_tools\home\.android"
if not exist "%ADB%" set "ADB=adb"
if "%ADB%"=="adb" where adb >nul 2>&1 || goto noadb
set "LAN="
set "DOTENV=%HERE%.env"
if not exist "%DOTENV%" set "DOTENV=%HERE%..\engagement_demo_pc\.env"
if exist "%DOTENV%" for /f "usebackq eol=# tokens=1,2 delims==# " %%a in ("%DOTENV%") do if /i "%%a"=="PHONE_IP" if not "%%b"=="" if /i not "%%b"=="xx.xxx.xxx.xxx" set "LAN=%%b:%PORT%"

rem the adb server: the one that is listening already, else one started here
set "UP="
netstat -ano -p TCP | findstr /c:"127.0.0.1:5037 " | findstr /c:"LISTENING" >nul && set "UP=1"
if not defined UP powershell -NoProfile -Command "Start-Process -WindowStyle Hidden -FilePath $env:ADB -ArgumentList 'nodaemon','server'"
for /l %%i in (1,1,15) do if not defined UP (
    ping -n 2 127.0.0.1 >nul
    netstat -ano -p TCP | findstr /c:"127.0.0.1:5037 " | findstr /c:"LISTENING" >nul && set "UP=1"
)
if not defined UP goto noserver

rem the phone on USB: the serial given, else the first device that is neither a network address nor a virtual phone
set "PHONE=%~1"
if not defined PHONE for /f "skip=1 tokens=1,2" %%a in ('""%ADB%" devices"') do if "%%b"=="device" if not defined PHONE (
    echo %%a| findstr ":" >nul || ( echo %%a| findstr /b /c:"emulator-" >nul || set "PHONE=%%a" )
)
if not defined PHONE goto lan

echo USB의 폰 %PHONE% 에 adb tcpip %PORT% 를 엽니다...
"%ADB%" -s %PHONE% tcpip %PORT%
if errorlevel 1 goto failed
rem (the phone's adb restarts: wait until it answers again, 30 s at most)
set "BACK="
for /l %%i in (1,1,15) do if not defined BACK (
    ping -n 3 127.0.0.1 >nul
    "%ADB%" -s %PHONE% get-state 2>nul | findstr /b /c:"device" >nul && set "BACK=1"
)
set "NOW="
if defined BACK for /f "tokens=1" %%p in ('""%ADB%" -s %PHONE% shell getprop service.adb.tcp.port"') do set "NOW=%%p"
if not "%NOW%"=="%PORT%" goto failed
set "RESULT=0"
echo.
echo 열렸습니다 - 포트 %PORT%.
echo 이제 USB를 빼고 폰을 허브에 꽂으면 랜으로 연결됩니다. 꽂은 뒤 이 파일을 한 번 더 실행하면 연결을 확인합니다.
echo 폰을 다시 켜면 닫히니 그때는 USB로 꽂고 다시 실행하세요.
goto done

:lan
"%ADB%" devices | findstr /c:"unauthorized" >nul && goto unauthorized
if not defined LAN goto nophone
echo USB에 꽂힌 폰이 없어 랜의 폰을 확인합니다 - %LAN% - 답이 없으면 30초쯤 걸립니다...
"%ADB%" devices | findstr /b /c:"%LAN%" | findstr /c:"offline" >nul && "%ADB%" disconnect %LAN% >nul 2>&1
"%ADB%" connect %LAN% 2>&1 | findstr /c:"connected to" >nul || goto nolan
"%ADB%" -s %LAN% get-state 2>nul | findstr /b /c:"device" >nul || goto nolan
set "RESULT=0"
echo.
echo 랜으로 연결되어 있습니다 - %LAN%.
goto done

:nolan
echo.
echo 랜의 폰이 답하지 않습니다. 허브의 랜이 잡혔는지 확인하세요.
echo 폰을 다시 켠 뒤라면 USB로 이 PC에 꽂고 이 파일을 다시 실행해야 합니다.
goto done

:nophone
echo.
echo USB에 꽂힌 폰이 없습니다. 폰을 USB로 이 PC에 꽂고 다시 실행하세요.
goto done

:unauthorized
echo.
echo 폰 화면의 "USB 디버깅을 허용하시겠습니까?"에서 허용을 누른 뒤 다시 실행하세요.
goto done

:failed
echo.
echo 열지 못했습니다. 폰의 개발자 옵션에서 USB 디버깅이 켜져 있는지 확인하고 다시 실행하세요.
goto done

:noserver
echo.
echo adb를 시작하지 못했습니다: %ADB%
goto done

:noadb
echo.
echo adb가 없습니다. Git Bash에서   bash _tools/setup.sh scrcpy   로 받거나 Android SDK의 platform-tools를 PATH에 넣으세요.
goto done

:done
echo.
pause
endlocal & exit /b %RESULT%
