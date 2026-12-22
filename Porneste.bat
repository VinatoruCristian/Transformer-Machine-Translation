@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto ready
echo Se pregateste mediul Python...
py -3.12 -m venv .venv
if exist ".venv\Scripts\python.exe" goto ready
python -m venv .venv
if not exist ".venv\Scripts\python.exe" goto fail
:ready
set "PY=.venv\Scripts\python.exe"
if exist ".venv\instalat.txt" goto launch
echo Prima instalare necesita internet. Asteapta pana se deschide browserul.
"%PY%" -m pip install -r interfata.txt
if errorlevel 1 goto fail
echo OK > ".venv\instalat.txt"
:launch
echo Lasa aceasta fereastra deschisa. Adresa locala este http://127.0.0.1:8501
"%PY%" -m streamlit run app.py --server.headless=false --server.port=8501 --browser.serverAddress=127.0.0.1
if errorlevel 1 goto fail
exit /b
:fail
echo Verifica instalarea Python 3.12 pe 64 de biti, conexiunea si mesajul de mai sus.
pause
