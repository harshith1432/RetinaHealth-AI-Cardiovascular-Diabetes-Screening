@echo off
setlocal EnableExtensions
title RetinaHealth AI - Setup, Update and Run
color 0B

rem ==================================================================
rem  RetinaHealth AI - one-click install / update / run
rem
rem  Put this file INSIDE the project folder and double-click it.
rem  (If no project is found, it is cloned next to this file.)
rem  Extract a ZIP first: do not run this file from inside the ZIP.
rem
rem   1. Lists the project files already on this PC
rem   2. Installs Git and Python 3.11 if missing (winget)
rem   3. Compares with GitHub, shows the differences, and updates
rem      only the changed or missing files (local edits are stashed)
rem   4. Creates a Python environment and installs packages (CPU PyTorch, timm, TF)
rem   5. Downloads the DR ensemble model weights (changed ones only)
rem   6. Checks / downloads the datasets
rem   7. Keeps an existing .env untouched (creates one only if missing)
rem   8. Starts the app at http://127.0.0.1:5000
rem ==================================================================

rem Git may replace this .bat during the update, and cmd reads a .bat
rem while running it. So run a temporary copy instead of this file.
if /i "%~1"=="--run" goto :main
copy /y "%~f0" "%TEMP%\RetinaHealth_Setup_and_Run.tmp.bat" >nul
"%TEMP%\RetinaHealth_Setup_and_Run.tmp.bat" --run "%~dp0."

:main
set "REPO_URL=https://github.com/harshith1432/RetinaHealth-AI-Cardiovascular-Diabetes-Screening.git"
set "REPO_NAME=RetinaHealth-AI-Cardiovascular-Diabetes-Screening"
set "PY_VER=3.11"
set "BASE_DIR=%~f2"

rem Short path for the Python environment: deep folders break pip installs.
if not defined RETINAHEALTH_VENV set "RETINAHEALTH_VENV=%LOCALAPPDATA%\RetinaHealth\venv"
set "VENV=%RETINAHEALTH_VENV%"
set "BACKUP_DIR=%LOCALAPPDATA%\RetinaHealth\backup"
set "FIND=%SystemRoot%\System32\find.exe"

rem Opening this file inside a ZIP runs it from a temporary folder.
echo "%BASE_DIR%" | "%FIND%" /i "\AppData\Local\Temp" >nul
if not errorlevel 1 goto :inside_zip

rem Look here, then one folder below, for an existing RetinaHealth project.
set "PROJECT_DIR="
call :try_project "%BASE_DIR%"
for /d %%d in ("%BASE_DIR%\*") do call :try_project "%%~fd"
set "IS_NEW=0"
if not defined PROJECT_DIR set "IS_NEW=1"
if not defined PROJECT_DIR set "PROJECT_DIR=%BASE_DIR%\%REPO_NAME%"

echo.
echo  ==============================================================
echo    RetinaHealth AI - Setup, Update and Run
echo    Project folder: %PROJECT_DIR%
echo  ==============================================================

rem ------------------------------------------------------------------
echo.
echo [1/8] Checking project files already on this PC...
rem ------------------------------------------------------------------
if "%IS_NEW%"=="1" (
    echo       No project found here. It will be downloaded from GitHub.
    goto :inventory_done
)
cd /d "%PROJECT_DIR%" || goto :fail
call :show_item "app.py"            "Main app"
call :show_item "requirements.txt"  "Package list"
call :show_item ".git"              "Git history"
call :show_item ".env"              "Settings file .env"
call :show_item "%VENV%"            "Python environment"
call :count_files "models\retinal_classifier" "*.pt" "Model weight files"
call :count_files "dataset" "*.jpeg" "EyePACS dataset images"
call :count_files "dataset_aptos\train_images" "*.png" "APTOS dataset images"
call :count_files "services" "*.py" "Service modules"
call :count_files "templates" "*.html" "HTML templates"
:inventory_done

rem ------------------------------------------------------------------
echo.
echo [2/8] Checking Git and Python %PY_VER%...
rem ------------------------------------------------------------------
call :find_git
if not defined GIT (
    echo       Git not found. Installing Git with winget...
    call :need_winget || goto :fail
    winget install --id Git.Git -e --source winget --accept-package-agreements --accept-source-agreements
    call :find_git
)
if not defined GIT (
    echo       ERROR: Git could not be installed. Install it from https://git-scm.com and run again.
    goto :fail
)
for /f "delims=" %%v in ('git --version') do echo       OK: %%v
rem Git settings for this window only; the PC's own Git config is not changed.
set "GIT_CONFIG_COUNT=5"
set "GIT_CONFIG_KEY_0=safe.directory"
set "GIT_CONFIG_VALUE_0=*"
set "GIT_CONFIG_KEY_1=core.longpaths"
set "GIT_CONFIG_VALUE_1=true"
set "GIT_CONFIG_KEY_2=user.name"
set "GIT_CONFIG_VALUE_2=RetinaHealth Setup"
set "GIT_CONFIG_KEY_3=user.email"
set "GIT_CONFIG_VALUE_3=setup@localhost"
set "GIT_CONFIG_KEY_4=core.safecrlf"
set "GIT_CONFIG_VALUE_4=false"

call :find_python
if not defined PYTHON (
    echo       Python %PY_VER% not found. Installing with winget...
    call :need_winget || goto :fail
    winget install --id Python.Python.%PY_VER% -e --source winget --scope user --accept-package-agreements --accept-source-agreements
    call :find_python
)
if not defined PYTHON (
    echo       ERROR: Python %PY_VER% could not be installed. Install it from https://www.python.org and run again.
    goto :fail
)
for /f "delims=" %%v in ('"%PYTHON%" --version') do echo       OK: %%v

rem PyTorch and TensorFlow need the Microsoft Visual C++ runtime.
if not exist "%SystemRoot%\System32\vcruntime140_1.dll" (
    echo       Installing Microsoft Visual C++ runtime...
    call :need_winget || goto :fail
    winget install --id Microsoft.VCRedist.2015+.x64 -e --source winget --accept-package-agreements --accept-source-agreements
)

rem ------------------------------------------------------------------
echo.
echo [3/8] Comparing with GitHub and updating changed files...
rem ------------------------------------------------------------------
if "%IS_NEW%"=="1" goto :clone_repo
if not exist "%PROJECT_DIR%\.git" goto :adopt_folder
git rev-parse -q --verify HEAD >nul 2>nul && goto :update_repo
goto :adopt_folder

:clone_repo
echo       Downloading the full project from GitHub...
git clone --progress "%REPO_URL%" "%PROJECT_DIR%" || goto :fail
cd /d "%PROJECT_DIR%" || goto :fail
for /f %%n in ('git ls-files ^| "%FIND%" /c /v ""') do echo       Downloaded %%n files.
goto :repo_done

:adopt_folder
rem Folder was copied without Git history (e.g. ZIP). Link it to GitHub
rem without touching any file yet, then compare.
echo       This folder has no Git history. Linking it to GitHub...
git init -q -b main || goto :fail
git remote add origin "%REPO_URL%" 2>nul
git fetch --progress origin main || goto :fail
git reset -q origin/main || goto :fail
call :report_local_diff "Files different from GitHub or missing on this PC"
goto :apply_update

:update_repo
cd /d "%PROJECT_DIR%" || goto :fail
git remote get-url origin >nul 2>nul || git remote add origin "%REPO_URL%"
echo       Checking GitHub for changes...
git fetch --progress origin main || goto :fail
set "REMOTE_CHANGES=0"
for /f %%n in ('git diff --name-only HEAD origin/main ^| "%FIND%" /c /v ""') do set "REMOTE_CHANGES=%%n"
if "%REMOTE_CHANGES%"=="0" (
    echo       GitHub has no new changes.
) else (
    echo       Files changed on GitHub since your version: %REMOTE_CHANGES%
    git --no-pager diff --name-status HEAD origin/main
)
call :report_local_diff "Files you edited on this PC"

:apply_update
rem Keep local edits of tracked files safe in a stash. .env and other
rem untracked/ignored files are never touched.
git diff --quiet HEAD
if errorlevel 1 (
    git stash push -q -m "auto-backup before RetinaHealth update" || goto :fail
    echo       Your edits were saved in a git stash. Restore with:  git stash pop
)
git merge-base --is-ancestor HEAD origin/main
if errorlevel 1 (
    echo       WARNING: This PC has its own commits. Kept your version, not updated.
    goto :repo_done
)
rem New GitHub files that already exist here untracked would block the update.
for /f "delims=" %%f in ('git -c core.quotepath^=false diff --name-only --diff-filter^=A HEAD origin/main') do call :backup_file "%%f"
git merge -q --ff-only origin/main || goto :fail
for /f %%n in ('git ls-files ^| "%FIND%" /c /v ""') do echo       Project now matches GitHub: %%n files.

:repo_done

rem ------------------------------------------------------------------
echo.
echo [4/8] Setting up Python environment and packages...
rem ------------------------------------------------------------------
set "VPY=%VENV%\Scripts\python.exe"
"%VPY%" -m pip --version >nul 2>nul
if errorlevel 1 (
    echo       Creating Python environment in "%VENV%" ...
    "%PYTHON%" -m venv --clear "%VENV%" || goto :fail
)

rem Skip the slow install when requirements.txt has not changed.
set "REQ_HASH="
for /f "skip=1 delims=" %%h in ('certutil -hashfile requirements.txt SHA256') do if not defined REQ_HASH set "REQ_HASH=%%h"
set "OLD_REQ_HASH="
if exist "%VENV%\requirements.sha256" set /p OLD_REQ_HASH=<"%VENV%\requirements.sha256"
if "%REQ_HASH%"=="%OLD_REQ_HASH%" (
    echo       Packages already installed. requirements.txt unchanged.
    goto :packages_done
)
echo       Upgrading pip...
"%VPY%" -m pip install --upgrade pip || goto :fail
echo.
echo       Installing PyTorch - CPU build, about 200 MB...
"%VPY%" -m pip install --progress-bar on torch torchvision --index-url https://download.pytorch.org/whl/cpu || goto :fail
echo.
echo       Installing project requirements - TensorFlow, timm, Flask and others...
"%VPY%" -m pip install --progress-bar on -r requirements.txt huggingface_hub || goto :fail
echo       Testing the installed packages...
"%VPY%" -c "import torch, timm, tensorflow, flask, sklearn, psycopg2" || goto :fail
> "%VENV%\requirements.sha256" echo %REQ_HASH%
echo       All packages installed.
:packages_done

rem ------------------------------------------------------------------
echo.
echo [5/8] Checking AI model weights - 80%% accuracy DR ensemble...
rem ------------------------------------------------------------------
"%VPY%" fetch_weights.py
if errorlevel 1 (
    echo       WARNING: Some model weights could not be downloaded.
    echo       The app will still run, using the older built-in model.
)

rem ------------------------------------------------------------------
echo.
echo [6/8] Checking datasets...
rem ------------------------------------------------------------------
call :count_files "dataset" "*.jpeg" "EyePACS images - from GitHub"
"%VPY%" -c "import huggingface_hub" 2>nul || "%VPY%" -m pip install -q huggingface_hub
echo       APTOS 2019 dataset - 3662 images, 8.6 GB, used only for retraining.
choice /c YN /t 20 /d Y /m "      Download or complete APTOS now? Auto-Yes in 20 s"
if errorlevel 2 (
    echo       Skipped APTOS.
) else (
    "%VPY%" fetch_aptos.py || echo       WARNING: APTOS download incomplete. Run this file again to resume.
)

rem ------------------------------------------------------------------
echo.
echo [7/8] Checking settings file .env...
rem ------------------------------------------------------------------
if exist ".env" (
    echo       .env already exists. Kept unchanged.
    goto :env_done
)
echo       No .env found. Creating one from .env.example ...
copy /y ".env.example" ".env" >nul
set /p "PGPASS=      PostgreSQL password for user 'postgres': "
set /p "ADMIN_USER=      Super admin username: "
set /p "ADMIN_PASS=      Super admin password: "
rem Values go through the environment so special characters stay intact.
"%VPY%" -c "import os,re,secrets;e=os.environ.get;p='.env';t=open(p,encoding='utf-8').read();t=re.sub(r'(?m)^PGPASSWORD=.*',lambda m:'PGPASSWORD='+e('PGPASS',''),t);t=re.sub(r'(?m)^SECRET_KEY=.*',lambda m:'SECRET_KEY='+secrets.token_hex(32),t);t+='\nSUPER_ADMIN_USERNAME='+e('ADMIN_USER','')+'\nSUPER_ADMIN_PASSWORD='+e('ADMIN_PASS','')+'\nSUPER_ADMIN_NAME=Super Admin\n';open(p,'w',encoding='utf-8').write(t)" || goto :fail
set "PGPASS="
set "ADMIN_USER="
set "ADMIN_PASS="
echo       .env created.
:env_done

rem ------------------------------------------------------------------
echo.
echo [8/8] Starting RetinaHealth AI...
rem ------------------------------------------------------------------
echo       Setup complete. The browser opens when the server is ready.
echo       Keep this window open. Press Ctrl+C or close it to stop the server.
echo.
start "" /b "%VPY%" -c "import time,socket,webbrowser as w;exec('for i in range(180):\n s=socket.socket()\n if s.connect_ex((\'127.0.0.1\',5000))==0:\n  w.open(\'http://127.0.0.1:5000\');break\n s.close();time.sleep(1)')"
"%VPY%" app.py
echo.
echo  Server stopped.
pause
exit /b 0

rem ==================================================================
rem  Helpers
rem ==================================================================
:try_project
if defined PROJECT_DIR exit /b 0
if exist "%~1\app1.py" if exist "%~1\services\retinal_service.py" set "PROJECT_DIR=%~1"
exit /b 0

:backup_file
set "REL=%~1"
set "REL=%REL:/=\%"
if not exist "%REL%" exit /b 0
if not exist "%BACKUP_DIR%" mkdir "%BACKUP_DIR%"
move /y "%REL%" "%BACKUP_DIR%\" >nul
echo       Replacing local copy of %REL% - old one kept in "%BACKUP_DIR%"
exit /b 0

:show_item
if exist "%~1" (echo       [found]   %~2) else (echo       [missing] %~2)
exit /b 0

:count_files
set "N=0"
if exist "%~1" for /f %%n in ('dir /s /b /a-d "%~1\%~2" 2^>nul ^| "%FIND%" /c /v ""') do set "N=%%n"
echo       %~3: %N%
exit /b 0

:report_local_diff
set "LOCAL_CHANGES=0"
for /f %%n in ('git status --porcelain --untracked-files^=no ^| "%FIND%" /c /v ""') do set "LOCAL_CHANGES=%%n"
if "%LOCAL_CHANGES%"=="0" (
    echo       %~1: none
) else (
    echo       %~1: %LOCAL_CHANGES%   [M = modified, D = missing]
    git status --short --untracked-files=no
)
exit /b 0

:find_git
set "GIT="
if exist "%ProgramFiles%\Git\cmd\git.exe" set "PATH=%PATH%;%ProgramFiles%\Git\cmd"
if exist "%LocalAppData%\Programs\Git\cmd\git.exe" set "PATH=%PATH%;%LocalAppData%\Programs\Git\cmd"
where git >nul 2>nul && set "GIT=1"
exit /b 0

:find_python
set "PYTHON="
if exist "%LocalAppData%\Programs\Python\Python311\python.exe" set "PYTHON=%LocalAppData%\Programs\Python\Python311\python.exe"
if not defined PYTHON if exist "%ProgramFiles%\Python311\python.exe" set "PYTHON=%ProgramFiles%\Python311\python.exe"
if not defined PYTHON for /f "delims=" %%p in ('py -%PY_VER% -c "import sys;print(sys.executable)" 2^>nul') do set "PYTHON=%%p"
exit /b 0

:need_winget
where winget >nul 2>nul && exit /b 0
echo       ERROR: winget is not available on this PC.
echo       Update "App Installer" from the Microsoft Store, or install the missing tool manually.
exit /b 1

:inside_zip
echo.
echo  ==============================================================
echo    STOP: this file was opened from inside a ZIP.
echo.
echo    1. Close this window.
echo    2. Right-click the ZIP file and choose "Extract All".
echo    3. Open the extracted project folder.
echo    4. Double-click this .bat file there.
echo  ==============================================================
pause
exit /b 1

:fail
echo.
echo  ==============================================================
echo    SETUP FAILED. Read the message above, fix it, and run again.
echo  ==============================================================
pause
exit /b 1
