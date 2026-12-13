@echo off
rem One-time setup: makes a private Python environment in .venv and installs
rem what the app needs. Safe to run again.
rem   setup.bat            picks the graphics runtime for this PC
rem   setup.bat nvidia     NVIDIA's own runtime (NVIDIA cards; fastest)
rem   setup.bat directml   DirectML (any DirectX 12 graphics card)
rem
rem Paths here stay relative (the folder may be "Silhouette-Maker (2)", and a
rem bracket from a path ends a block in a batch file).
setlocal
cd /d "%~dp0"
set "VPY=.venv\Scripts\python.exe"

rem A setup whose Python was removed from the PC, or whose folder was moved,
rem cannot start any more: make it again.
if not exist "%VPY%" goto :newsetup
"%VPY%" -c "" >nul 2>&1 && goto :packages
echo The Python this setup was made with is gone, or the folder was moved.
echo Setting up again ...
rmdir /s /q ".venv"

:newsetup
call :findpython
if not defined PY call :getpython
if not defined PY goto :nopython
echo Setting up with %PYNAME% ...
%PY% -m venv .venv || goto :fail

:packages
echo.
echo Getting what the app needs. The first time this is a download of about
echo 400 MB and takes a few minutes; the lines below show it is working.
echo.
"%VPY%" -m pip install --quiet --disable-pip-version-check --upgrade pip || goto :fail
"%VPY%" -m pip install --disable-pip-version-check --no-warn-script-location -r requirements.txt || goto :fail

rem The cut-out models run through onnxruntime, which comes in builds that
rem cannot be installed side by side. NVIDIA's own runtime makes the best
rem model about ten times faster than DirectML, but only NVIDIA cards have it.
rem Run without a choice, setup keeps a graphics runtime that already works.
set "RT=%~1"
if "%~1"=="" "%VPY%" -c "import engine, sys; sys.exit(engine.runtime() == 'cpu')" >nul 2>&1 && goto :done
if not defined RT set "RT=directml"
if "%~1"=="" nvidia-smi >nul 2>&1 && set "RT=nvidia"
"%VPY%" -c "import engine, sys; sys.exit(engine.runtime() != '%RT%')" >nul 2>&1 && goto :done
if /i not "%RT%"=="nvidia" goto :directml

echo.
echo This PC has an NVIDIA graphics card. Installing NVIDIA's runtime for the
echo best cut-out model: a download of about 2.2 GB, one time only.
"%VPY%" -m pip uninstall --quiet -y onnxruntime onnxruntime-directml onnxruntime-gpu >nul 2>&1
"%VPY%" -m pip install --disable-pip-version-check "onnxruntime-gpu[cuda,cudnn]" || goto :directml
"%VPY%" -c "import engine, sys; sys.exit(not engine.cuda_works())" && goto :done
echo.
echo NVIDIA's runtime could not run on this PC ^(the graphics driver may be too
echo old^). Using DirectML instead.

:directml
"%VPY%" -m pip uninstall --quiet -y onnxruntime onnxruntime-gpu onnxruntime-directml >nul 2>&1
for /f "delims==" %%P in ('%VPY% -m pip list --format^=freeze 2^>nul ^| findstr /b /i nvidia-') do "%VPY%" -m pip uninstall --quiet -y %%P
"%VPY%" -m pip install --quiet --disable-pip-version-check onnxruntime-directml || goto :fail

:done
echo.
echo Setup finished.
exit /b 0

:fail
echo.
echo Setup did not finish. Check the message above, then run setup.bat again:
echo it carries on from where it stopped. The README's "If something goes
echo wrong" section lists the usual causes.
exit /b 1

:nopython
echo.
echo Setup could not get Python by itself. Install Python 3.13 from
echo   https://www.python.org/downloads/latest/python3.13/
echo ^(on that page: Files, then "Windows installer (64-bit)"^), then run this
echo again. The newest Python ^(3.15^) does not work yet: one part the app uses
echo has no build for it.
exit /b 1

rem ---- A 64-bit Python from 3.10 to 3.14: the app's own copy, then the PC's.
:findpython
set "PY="
set "PYNAME="
set "FITS=import sys; v = sys.version_info; raise SystemExit(v[0] != 3 or not 10 <= v[1] <= 14 or sys.maxsize < 2**32)"
rem The Python install manager's "py" may install the newest Python when the
rem PC has none; setup must not cause that just by looking.
set "PYTHON_MANAGER_AUTOMATIC_INSTALL=0"
if exist ".python\python.exe" call :try ".python\python.exe" "its own Python"
for %%V in (3.12 3.13 3.14 3.11 3.10) do if not defined PY call :try "py -%%V" "Python %%V"
if not defined PY call :try "python" "the PC's Python"
exit /b 0

:try
%~1 -c "%FITS%" >nul 2>&1 || exit /b 0
set "PY=%~1"
set "PYNAME=%~2"
exit /b 0

rem ---- No Python that fits: get one for the app alone, into .python here.
:getpython
echo.
echo This PC has no Python from 3.10 to 3.14 ^(the newest, 3.15, does not work
echo yet with one part the app uses^).
echo Getting Python 3.13 for Silhouette Maker alone: about 15 MB from nuget.org,
echo where the Python Software Foundation publishes it. It is kept in this
echo folder; nothing is installed on the PC and no other Python is changed.
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "tools\get-python.ps1" || exit /b 0
call :try ".python\python.exe" "its own Python 3.13"
exit /b 0
