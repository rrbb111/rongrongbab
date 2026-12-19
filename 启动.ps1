param(
    [string]$PythonPath = "",
    [int]$Port = 8765
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = "1"
if (-not $PythonPath) {
    $candidate = Get-Command python -ErrorAction SilentlyContinue
    if (-not $candidate) { throw "Install Python 3.12 or specify its executable with -PythonPath." }
    $PythonPath = $candidate.Source
}
& $PythonPath -m pip install --timeout 120 --retries 5 -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed. Check the network or Python environment." }
Write-Host "Open http://127.0.0.1:$Port in your browser. Press Ctrl+C to stop."
& $PythonPath app.py --port $Port
if ($LASTEXITCODE -ne 0) { throw "Server startup failed. Check the port and logs." }
