# Gera PDF A0 e PNG de pré-visualização do pôster com o Edge headless.
# Uso: powershell -ExecutionPolicy Bypass -File src\poster_render.ps1
$ErrorActionPreference = "Stop"
$raiz = Split-Path -Parent $PSScriptRoot
$dir = Join-Path $raiz "entregas\C_poster"
$html = Join-Path $dir "poster.html"
$pdf = Join-Path $dir "poster_time01.pdf"
$png = Join-Path $dir "preview.png"
$edge = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
if (-not (Test-Path $edge)) { $edge = "C:\Program Files\Microsoft\Edge\Application\msedge.exe" }
$url = "file:///" + ($html -replace "\\", "/")
$perfil = Join-Path $env:TEMP "edge_poster_perfil"
& $edge --headless --disable-gpu --no-pdf-header-footer --user-data-dir="$perfil" --print-to-pdf="$pdf" $url | Out-Null
# 841 x 1189 mm a 96 dpi = 3179 x 4494 px; preview na metade (fator 0,5)
& $edge --headless --disable-gpu --hide-scrollbars --user-data-dir="$perfil" --force-device-scale-factor=0.5 --window-size=3179,4494 --screenshot="$png" $url | Out-Null
Start-Sleep -Seconds 1
Get-Item $pdf, $png | Select-Object Name, Length
