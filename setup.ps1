# Windows setup:  powershell -ExecutionPolicy Bypass -File .\setup.ps1          (CPU)
#                 powershell -ExecutionPolicy Bypass -File .\setup.ps1 -Cuda    (NVIDIA GPU, CUDA 12.6)
param([switch]$Cuda)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    Write-Host 'Creating virtual environment .venv ...'
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Could not create .venv. Install Python 3.10-3.13 from python.org first.' }
}
$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
& $py -m pip install --upgrade pip
$variant = if ($Cuda) { 'cu126' } else { 'cpu' }
# Explicit +cpu / +cu126 builds so -Cuda replaces an existing CPU build.
& $py -m pip install "torch==2.8.0+$variant" "torchvision==0.23.0+$variant" --index-url "https://download.pytorch.org/whl/$variant"
if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed.' }
& $py -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
# Models are already in .models\ when you use the full zip; this only downloads what is missing.
& $py voice_annotator.py prepare
if ($LASTEXITCODE -ne 0) { throw 'Model preparation failed. Check the internet connection and run setup again.' }
& $py -m unittest discover -s tests
Write-Host ''
Write-Host 'Ready. Start the web app with:   .\.venv\Scripts\python.exe app.py' -ForegroundColor Green
Write-Host 'Terminal image demo:             .\.venv\Scripts\python.exe voice_annotator.py demo --image demo_images\aquarium_colorful.jpg' -ForegroundColor Green
