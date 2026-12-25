# Run in its own PowerShell process. No activation or persistent environment changes.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:UV_CACHE_DIR = "$PSScriptRoot\.runtime\cache"
$env:UV_PYTHON_INSTALL_DIR = "$PSScriptRoot\.runtime\python"
$env:UV_PROJECT_ENVIRONMENT = "$PSScriptRoot\.runtime\venv"
$env:UV_PYTHON_INSTALL_REGISTRY = '0'
$env:UV_CONCURRENT_DOWNLOADS = '2'
$env:UV_CONCURRENT_INSTALLS = '2'
$env:RAYON_NUM_THREADS = '2'
$env:UV_CONCURRENT_BUILDS = '1'
$env:UV_MANAGED_PYTHON = '1'
$env:UV_SYSTEM_CERTS = '1'
if ($env:SSL_CERT_DIR -and !(Test-Path -LiteralPath $env:SSL_CERT_DIR)) { $env:SSL_CERT_DIR = $null }
uv python install 3.12.14 --no-bin --no-registry
if ($LASTEXITCODE) { exit $LASTEXITCODE }
uv sync --locked --python 3.12.14
exit $LASTEXITCODE
