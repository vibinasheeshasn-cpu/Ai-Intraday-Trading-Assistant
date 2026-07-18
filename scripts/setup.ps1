$ErrorActionPreference = 'Stop'
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
