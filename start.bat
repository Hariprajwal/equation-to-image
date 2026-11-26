@echo off
setlocal
cd /d "%~dp0"

if "%~1"=="" goto launch_studio

echo [EQIMG] Encoding "%~1" into equation...
python engine\eqimg_engine.py roundtrip --input "%~1" --mode hybrid --max-side 160 --gaussians 64 --finer-dim 36 --steps 500 --out-dir outputs\cli_roundtrip
pause
goto :eof

:launch_studio
echo Starting EQIMG Engine Studio at http://127.0.0.1:8765 ...
echo (Keep this window open while using the engine in your browser.)
python engine\studio_server.py --port 8765 --open-browser
pause
