param([ValidateSet('setup','test','smoke','full','report','verify')][string]$Task = 'full')
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $env:UV_CACHE_DIR = Join-Path $PSScriptRoot '.uv-cache'
    # Find the user's uv-managed interpreters beside the project after a move.
    $workspaceParent = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    $managedPythonDir = Join-Path $workspaceParent '自建环境\.uv-python'
    $python = '3.12.15'
    $managedPython = Join-Path $managedPythonDir 'cpython-3.12.15-windows-x86_64-none\python.exe'
    if (Test-Path -LiteralPath $managedPython) {
        $env:UV_PYTHON_INSTALL_DIR = $managedPythonDir
        $python = $managedPython
    }
    $env:OMP_NUM_THREADS = '1'
    $env:MKL_NUM_THREADS = '1'
    $env:PYTHONUTF8 = '1'
    if ($Task -eq 'setup') {
        & uv sync --locked --python $python
    } else {
        & uv run --frozen --python $python python scripts/pipeline.py $Task
    }
    if ($LASTEXITCODE -ne 0) { throw "R1 $Task failed: exit $LASTEXITCODE" }
} finally {
    Pop-Location
}
