# Sets up a private Python for the tests and starts them. No administrator rights needed.
# Everything goes to %LOCALAPPDATA%\InvisiSpeechTests; delete that folder to remove it all.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$uvVersion = '0.14.0'
$uvHash = @{
  'x86_64'  = '4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f'
  'aarch64' = '8499027486706f43a068b484e8ff22cc2eafe84d9207da46de848832544ff404'
}
try {
  $data = Join-Path $env:LOCALAPPDATA 'InvisiSpeechTests'
  $tools = Join-Path $data "tools\uv-$uvVersion"
  $venv = Join-Path $data 'venv'
  $python = Join-Path $venv 'Scripts\python.exe'
  $uv = Join-Path $tools 'uv.exe'
  $env:UV_PYTHON_INSTALL_DIR = Join-Path $data 'python'
  $env:UV_CACHE_DIR = Join-Path $data 'cache'
  New-Item -ItemType Directory -Force -Path $tools | Out-Null

  if (-not (Test-Path $uv)) {
    Write-Host 'Getting the installer...'
    $arch = if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { 'aarch64' } else { 'x86_64' }
    $zip = Join-Path $data 'uv.zip'
    Invoke-WebRequest -UseBasicParsing -OutFile $zip "https://github.com/astral-sh/uv/releases/download/$uvVersion/uv-$arch-pc-windows-msvc.zip"
    if ((Get-FileHash -Algorithm SHA256 $zip).Hash -ne $uvHash[$arch]) {
      Remove-Item $zip
      throw 'The installer download is damaged. Please start again.'
    }
    Expand-Archive -Force $zip $tools
    Remove-Item $zip
  }

  Write-Host 'Preparing Python (a few minutes the first time)...'
  if (-not (Test-Path $python)) {
    & $uv venv --quiet --managed-python --python 3.13 $venv
    if ($LASTEXITCODE) { throw 'Python could not be set up.' }
  }
  & $uv pip install --quiet --python $python --only-binary ':all:' --require-hashes -r (Join-Path $PSScriptRoot 'requirements.lock')
  if ($LASTEXITCODE) { throw 'The needed packages could not be installed.' }

  $env:PYTHONPATH = $PSScriptRoot
  $env:PYTHONUTF8 = '1'
  & $python -m labtest
} catch {
  Write-Host ''
  Write-Host "Something went wrong: $($_.Exception.Message)" -ForegroundColor Red
  Write-Host 'Check the internet connection and start again. If it repeats, send a photo of this window.'
}
