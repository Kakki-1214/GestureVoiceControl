@echo off
chcp 65001 >nul
echo ================================================
echo Voice Controller - Nuitka Build Script
echo ================================================
echo.
echo This will build main.py into a standalone EXE.
echo Build time: approximately 10-30 minutes
echo.
echo Press any key to start building...
pause >nul

echo.
echo Starting Nuitka build...
echo.

python -m nuitka ^
    --standalone ^
    --windows-console-mode=attach ^
    --windows-icon-from-ico=app_icon.ico ^
    --enable-plugin=tk-inter ^
    --include-package=customtkinter ^
    --include-package=PIL ^
    --include-package=cv2 ^
    --include-package=numpy ^
    --include-package=yaml ^
    --include-package=sklearn ^
    --include-package=services ^
    --include-package=services.speaker_recognition ^
    --include-package=speech_recognition ^
    --include-package=librosa ^
    --include-package=soundfile ^
    --nofollow-import-to=torch ^
    --nofollow-import-to=torchaudio ^
    --nofollow-import-to=torchvision ^
    --nofollow-import-to=tensorflow ^
    --nofollow-import-to=keras ^
    --nofollow-import-to=ultralytics ^
    --nofollow-import-to=pytest ^
    --nofollow-import-to=matplotlib ^
    --nofollow-import-to=IPython ^
    --nofollow-import-to=jupyter ^
    --nofollow-import-to=numba ^
    --output-dir=. ^
    main.py

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Build FAILED with error code %ERRORLEVEL%
    pause
    exit /b %ERRORLEVEL%
)

echo.
echo ================================================
echo Build completed! Running post-build script...
echo ================================================
echo.

call post_build.bat

echo.
echo ================================================
echo ALL DONE!
echo ================================================
echo.
echo Your executable is ready at:
echo   %CD%\main.dist\main.exe
echo.
echo To test, run:
echo   cd main.dist
echo   main.exe
echo.
pause
