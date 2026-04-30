@echo off
REM Upload to GitHub: porknbins/isangcasengrhc
REM Windows batch script

echo ========================================
echo Uploading to GitHub
echo Repository: porknbins/isangcasengrhc
echo ========================================
echo.

REM Check if git is installed
git --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Git is not installed!
    echo Please install Git from: https://git-scm.com/download/win
    pause
    exit /b 1
)

REM Initialize git if needed
if not exist .git (
    echo Initializing Git repository...
    git init
    git remote add origin https://github.com/porknbins/isangcasengrhc.git
    echo.
)

REM Add all files
echo Adding files...
git add .
echo.

REM Commit
echo Committing changes...
set timestamp=%date% %time%
git commit -m "Update: %timestamp%"
echo.

REM Push to GitHub
echo Pushing to GitHub...
git branch -M main
git push -u origin main
echo.

if errorlevel 1 (
    echo.
    echo ========================================
    echo UPLOAD FAILED
    echo ========================================
    echo.
    echo Possible issues:
    echo 1. Authentication required - use Personal Access Token
    echo 2. Repository doesn't exist
    echo 3. No internet connection
    echo.
    echo See GITHUB_UPLOAD_GUIDE.md for help
    pause
    exit /b 1
)

echo ========================================
echo UPLOAD SUCCESSFUL!
echo ========================================
echo.
echo View your repository at:
echo https://github.com/porknbins/isangcasengrhc
echo.
pause
