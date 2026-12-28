Set-Location -LiteralPath $PSScriptRoot
py -3.12 -m uvicorn app:app --host 127.0.0.1 --port 8510 --no-access-log

