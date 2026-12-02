@echo off
rem Gets the newest version from GitHub and puts it over this folder. Your
rem photos and silhouettes (data) and the installed libraries (.venv) stay, so
rem nothing is set up or downloaded again. Close the app before running this.
title Update Silhouette Maker
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" ( echo Nothing to update yet: start Silhouette Maker once first. & pause & exit /b 1 )
rem One line on purpose: the update may replace this very file while it runs,
rem and a line already read is carried out to its end.
".venv\Scripts\python.exe" tools\update.py & echo. & pause & exit /b
