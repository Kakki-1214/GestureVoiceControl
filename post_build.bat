@echo off
chcp 65001 >nul
echo ========================================
echo Post-Build: Copying required files
echo ========================================

set DIST_DIR=main.dist

if not exist "%DIST_DIR%" (
    echo Error: %DIST_DIR% folder not found!
    echo Please run Nuitka build first.
    pause
    exit /b 1
)

echo.
echo Copying config.yaml...
copy /Y "config.yaml" "%DIST_DIR%\" >nul 2>&1

echo Copying yolov8n-pose.pt...
copy /Y "yolov8n-pose.pt" "%DIST_DIR%\" >nul 2>&1

echo Copying speaker_model_dl.keras...
copy /Y "speaker_model_dl.keras" "%DIST_DIR%\" >nul 2>&1

echo.
echo Copying my_voice_samples folder...
if exist "my_voice_samples" (
    xcopy /E /I /Y "my_voice_samples" "%DIST_DIR%\my_voice_samples" >nul 2>&1
)

echo Copying others_voice_samples folder...
if exist "others_voice_samples" (
    xcopy /E /I /Y "others_voice_samples" "%DIST_DIR%\others_voice_samples" >nul 2>&1
)

echo Copying services folder...
if exist "services" (
    xcopy /E /I /Y "services" "%DIST_DIR%\services" >nul 2>&1
)

echo.
echo ========================================
echo Done! Files copied to %DIST_DIR%
echo ========================================
echo.
echo To run the application:
echo   cd %DIST_DIR%
echo   main.exe
echo.
pause
