@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0dev-runner.ps1" %*
