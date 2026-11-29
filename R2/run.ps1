param([ValidateSet('setup','test','experiment')][string]$Task='test')
$ErrorActionPreference='Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $env:UV_CACHE_DIR = Join-Path $PSScriptRoot '.uv-cache'
    $shared = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) '自建环境\.uv-python'
    $installed = Join-Path $shared 'cpython-3.12.15-windows-x86_64-none\python.exe'
    $python = '3.12.15'
    if (Test-Path -LiteralPath $installed) {
        $env:UV_PYTHON_INSTALL_DIR = $shared
        $python = $installed
    }
    $env:PYTHONUTF8 = '1'
    $env:OMP_NUM_THREADS = '1'
    $env:MKL_NUM_THREADS = '1'
    switch ($Task) {
        'setup' { & uv sync --locked --python $python }
        'test' { & .\.venv\Scripts\python.exe -m unittest -v }
        'experiment' { & .\.venv\Scripts\python.exe experiment.py }
    }
    if ($LASTEXITCODE -ne 0) { throw "R2 $Task failed with exit $LASTEXITCODE" }
} finally { Pop-Location }
