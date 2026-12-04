param(
    [switch]$Install,
    [switch]$SkipBuild,
    [ValidateRange(1, 65535)][int]$Port = 8000
)

$ErrorActionPreference = 'Stop'
$projectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$pythonPath = Join-Path $projectRoot '.venv/Scripts/python.exe'
$frontendPath = Join-Path $projectRoot 'App'

if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw 'Create the project .venv first. See App/README.md.'
}

Push-Location -LiteralPath $projectRoot
try {
    if ($Install) {
        & $pythonPath -m pip install -r requirements-web.lock
        if ($LASTEXITCODE -ne 0) { throw 'Python dependency installation failed.' }
        & npm.cmd ci --prefix $frontendPath
        if ($LASTEXITCODE -ne 0) { throw 'Vue dependency installation failed.' }
    }
    if (-not $SkipBuild) {
        if (-not (Test-Path -LiteralPath (Join-Path $frontendPath 'node_modules'))) {
            throw 'Vue dependencies missing. Run this script with -Install.'
        }
        & npm.cmd run build --prefix $frontendPath
        if ($LASTEXITCODE -ne 0) { throw 'Vue build failed.' }
    }
    if (-not (Test-Path -LiteralPath (Join-Path $frontendPath 'dist/index.html'))) {
        throw 'App/dist/index.html missing. Build the Vue application first.'
    }
    Write-Host "Open http://127.0.0.1:$Port in your browser. Press Ctrl+C to stop."
    & $pythonPath -m cv_object_detection.web --port $Port
    if ($LASTEXITCODE -ne 0) { throw 'Detection service exited with an error.' }
}
finally {
    Pop-Location
}
