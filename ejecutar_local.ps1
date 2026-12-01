param([ValidateSet('comprobar', 'entrenar', 'api')][string]$Modo = 'comprobar')
$ErrorActionPreference = 'Stop'
$taskRoot = $PSScriptRoot
$runtimePython = Join-Path $taskRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $runtimePython)) { throw 'Crea .venv e instala requirements.txt siguiendo el README.' }
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
Push-Location -LiteralPath $taskRoot
try {
    if ($Modo -eq 'entrenar') {
        & $runtimePython -u 'Desafio_Lechuzas\01_clusterizacion_y_eda.py'
        if ($LASTEXITCODE -ne 0) { throw 'Fallo el entrenamiento de K-Means' }
        & $runtimePython -u 'Desafio_Lechuzas\02_entrenar_clasificador.py'
        if ($LASTEXITCODE -ne 0) { throw 'Fallo el entrenamiento de Random Forest' }
    }
    if ($Modo -eq 'api') {
        & $runtimePython -u -m uvicorn Desafio_Lechuzas.main:app --host 127.0.0.1 --port 8000 --http h11 --ws none
    } else {
        # Start-Process evita que Windows PowerShell 5.1 trate como error los avisos que uvicorn escribe en stderr
        $log = Join-Path $taskRoot 'Desafio_Lechuzas\ejecucion_pruebas.log'
        $logErr = Join-Path $taskRoot 'Desafio_Lechuzas\ejecucion_pruebas_servidor.log'
        $proc = Start-Process -FilePath $runtimePython -ArgumentList '-u', 'comprobar_ejecucion.py', '--local-server' `
            -NoNewWindow -Wait -PassThru -RedirectStandardOutput $log -RedirectStandardError $logErr
        Get-Content -LiteralPath $log -Encoding UTF8
        $taskExitCode = $proc.ExitCode
    }
    if ($null -eq $taskExitCode) { $taskExitCode = $LASTEXITCODE }
} finally {
    Pop-Location
}
exit $taskExitCode
