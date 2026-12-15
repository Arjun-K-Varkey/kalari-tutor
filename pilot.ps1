param(
    [string]$SiteDir = "D:\Workspace\Personal\Learn\Website\Personal\ai-kalari-main\ai-kalari-main"
)

$ErrorActionPreference = "Stop"

if (-not $env:KALARI_API_KEY) {
    Write-Error "Set KALARI_API_KEY in your environment before starting the pilot."
}
if (-not $env:KALARI_BASE_URL) { $env:KALARI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai" }
if (-not $env:KALARI_TUTOR_MODEL) { $env:KALARI_TUTOR_MODEL = "gemini-3.5-flash-lite" }

$lanIp = python -c "import server; print(server.lan_ip())"
$env:PYTHONUTF8 = "1"
$env:AASHAN_PILOT = "1"
$env:AASHAN_LOG_SESSIONS = "1"
$env:AASHAN_HOST = "0.0.0.0"
$env:AASHAN_PORT = "8787"
$env:AASHAN_ALLOWED_ORIGINS = "http://localhost:4321,http://127.0.0.1:4321,http://${lanIp}:4321"

$env:PUBLIC_AASHAN_ENABLED = "true"
$env:PUBLIC_AASHAN_PILOT = "1"

Write-Host "Starting Kalari Aashan API on http://0.0.0.0:8787 ..."
$tutorProc = Start-Process -FilePath "python" -ArgumentList "server.py" -NoNewWindow -PassThru

Write-Host ""
Write-Host "=== Phone / LAN Pilot URLs ==="
Write-Host "  Pilot picker : http://${lanIp}:4321/aashan-pilot"
Write-Host "  Lesson 3     : http://${lanIp}:4321/articles/03-why-math-for-ai"
Write-Host "=============================="
Write-Host ""

try {
    Push-Location $SiteDir
    npm run dev -- --host 0.0.0.0
} finally {
    Pop-Location
    if ($tutorProc -and -not $tutorProc.HasExited) {
        Stop-Process -Id $tutorProc.Id -Force
    }
}
