@echo off
title Toggle Python venv (Activate / Deactivate)
echo ===============================================================
echo  Python venv Toggle (Activate / Deactivate)
echo  Folder: "%CD%"
echo ===============================================================
echo.

:: ----------------------------
:: If an env is already active -> offer deactivate
:: ----------------------------
if defined VIRTUAL_ENV goto :DEACT_MODE

:: ----------------------------
:: No active env -> offer activate from list
:: ----------------------------
goto :ACT_MODE


:DEACT_MODE
for %%A in ("%VIRTUAL_ENV%") do set "ACTIVE_NAME=%%~nxA"
echo Active environment detected:
echo   Name : "%ACTIVE_NAME%"
echo   Path : "%VIRTUAL_ENV%"
echo.
echo [1] Deactivate "%ACTIVE_NAME%"
echo.

set "CH="
set /p CH=Choose number to deactivate (Enter = cancel): 
if "%CH%"=="" goto :END
if not "%CH%"=="1" (
    echo Invalid choice. Cancel.
    goto :END
)

if exist "%VIRTUAL_ENV%\Scripts\deactivate.bat" (
    call "%VIRTUAL_ENV%\Scripts\deactivate.bat"
) else (
    :: fallback
    call deactivate >nul 2>&1
)

echo.
if not defined VIRTUAL_ENV (
    echo ✅ "%ACTIVE_NAME%" deactivated.
    echo No other environment is active now.
) else (
    echo ❌ Deactivation failed. Still active:
    echo   "%VIRTUAL_ENV%"
)
goto :END


:ACT_MODE
setlocal EnableDelayedExpansion
set /a count=0

for /d %%D in (*) do (
    if exist "%%D\Scripts\activate.bat" (
        set /a count+=1
        set "envName[!count!]=%%D"
    )
)

if !count! EQU 0 (
    echo No environments found in "%CD%".
    echo Tip: venv folder-er vitore normally Scripts\activate.bat thake.
    endlocal
    goto :END
)

echo Available environments:
for /l %%i in (1,1,!count!) do (
    call echo [%%i] %%envName[%%i]%%
)

echo.
set "CH="
set /p CH=Choose number to activate (Enter = cancel): 
if "!CH!"=="" (
    endlocal
    goto :END
)

set "CHOSEN_NAME="
call set "CHOSEN_NAME=%%envName[%CH%]%%"

if "!CHOSEN_NAME!"=="" (
    echo Invalid choice. Cancel.
    endlocal
    goto :END
)

set "ACT_PATH=%CD%\!CHOSEN_NAME!\Scripts\activate.bat"

:: Activate AFTER endlocal, so activation persists in the terminal
for /f "delims=" %%A in ("!ACT_PATH!") do (
    endlocal
    call "%%A"
)

echo.
if defined VIRTUAL_ENV (
    for %%A in ("%VIRTUAL_ENV%") do set "ACTIVE_NAME=%%~nxA"
    echo ✅ Activated: "%ACTIVE_NAME%"
    echo VIRTUAL_ENV: "%VIRTUAL_ENV%"
) else (
    echo ❌ Activation failed.
)

goto :END


:END
echo.
