@echo off
rem StudyRhythm: builds the executable that shows the smartphone's screen on this PC.
rem   build_screen.cmd      -> smartphone_screen.exe here, and a copy one folder up (the top folder, where the other
rem                            executables are)
rem The executable only runs phone_screen.cmd of this folder (smartphone_screen.cs), so it is a few kB and needs no
rem build tools: the compiler is the C# compiler that comes with Windows (.NET Framework 4, csc.exe).
rem To show the screen, scrcpy has to be in _tools:   bash _tools/setup.sh   (or   bash _tools/setup.sh scrcpy   for
rem scrcpy alone).
setlocal
set "HERE=%~dp0"
set "CSC=%SystemRoot%\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if not exist "%CSC%" set "CSC=%SystemRoot%\Microsoft.NET\Framework\v4.0.30319\csc.exe"
if not exist "%CSC%" (
    echo The C# compiler of Windows is not here: %CSC%
    exit /b 1
)
set "OUT=smartphone_screen.exe"
"%CSC%" /nologo /codepage:65001 /target:exe /optimize+ /win32icon:"%HERE%smartphone_screen.ico" /out:"%HERE%%OUT%" "%HERE%smartphone_screen.cs"
if errorlevel 1 exit /b 1
copy /y "%HERE%%OUT%" "%HERE%..\%OUT%" >nul
echo built %HERE%%OUT%  (and ..\%OUT%)
endlocal
