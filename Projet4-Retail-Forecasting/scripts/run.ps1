#requires -Version 5.1
<# Lanceur Windows des commandes actuelles, sans Bash ni Make. #>
param([string]$Task = 'help', [string]$Extras = 'aws,ui')
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
$py = Join-Path (Get-Location) '.venv\Scripts\python.exe'

function Invoke-Py {
    param([string[]]$Arguments)
    & $py @Arguments
    if ($LASTEXITCODE -ne 0) { throw "La commande Python a échoué ($LASTEXITCODE)." }
}

$commands = @{
    'test' = @('-m', 'pytest', '-q')
    'aws-bucket' = @('-m', 'infra.aws.resources', 'bucket')
    'aws-inventory' = @('-m', 'infra.aws.resources', 'inventory')
    'aws-workflows-up' = @('-m', 'infra.aws.workflows', 'up')
    'aws-workflows-print' = @('-m', 'infra.aws.workflows', 'print')
    'aws-workflows-status' = @('-m', 'infra.aws.workflows', 'status')
    'aws-training-run' = @('-m', 'infra.aws.workflows', 'run', '--mode', 'training', '--wait')
    'aws-inference-run' = @('-m', 'infra.aws.workflows', 'run', '--mode', 'inference', '--wait')
    'aws-dashboard' = @('-m', 'infra.aws.dashboard_host')
    'aws-dashboard-create' = @('-m', 'infra.aws.dashboard_host', '--create')
    'aws-firehose-up' = @('-m', 'infra.aws.firehose_direct', 'up')
    'aws-firehose-status' = @('-m', 'infra.aws.firehose_direct', 'status')
    'aws-firehose-down' = @('-m', 'infra.aws.firehose_direct', 'down')
    'kafka-up' = @('-m', 'infra.aws.ec2_kafka', 'up', '--with-deps')
    'kafka-run' = @('-m', 'infra.aws.ec2_kafka', 'run', '--limit', '20000')
    'kafka-status' = @('-m', 'infra.aws.ec2_kafka', 'status')
    'kafka-down' = @('-m', 'infra.aws.ec2_kafka', 'down')
    'sagemaker-tune' = @('-m', 'infra.sagemaker.tuning', '--wait')
    'sagemaker-deploy' = @('-m', 'infra.sagemaker.deploy', 'up')
    'sagemaker-deploy-invoke' = @('-m', 'infra.sagemaker.deploy', 'invoke')
    'sagemaker-deploy-down' = @('-m', 'infra.sagemaker.deploy', 'down')
    'athena' = @('-m', 'infra.athena.setup')
    'brief' = @('-m', 'retail_forecast.agent.brief')
    'dashboard' = @('-m', 'streamlit', 'run', 'dashboards/streamlit/app.py', '--server.port', '8501')
    'data' = @('-m', 'retail_forecast.data.simulate', '--out', 'data/raw/sales.parquet')
    'train-quick' = @('-m', 'retail_forecast.train.train_lgbm', '--sample', '0.2', '--estimators', '200')
    'slides' = @('docs/build_slides.py')
    'report-final' = @('docs/build_final_report.py')
}

if ($Task -eq 'help') {
    Write-Host 'Départ : setup, env, configurer .env, aws-workflows-up.'
    Write-Host 'CSV réel : utiliser retail-csv-training / retail-csv-inference dans la console AWS.'
    Write-Host ($commands.Keys | Sort-Object | Out-String)
    exit 0
}
if ($Task -eq 'setup') {
    if (-not (Test-Path $py)) {
        & python -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Python 3.10+ requis.' }
    }
    Invoke-Py -Arguments @('-m', 'pip', 'install', '-e', ".[${Extras}]")
    exit 0
}
if ($Task -eq 'env') {
    if (-not (Test-Path '.env')) { Copy-Item '.env.example' '.env' }
    exit 0
}
if (-not (Test-Path $py)) { throw 'Exécuter .\scripts\run.ps1 setup auparavant.' }
if (-not $commands.ContainsKey($Task)) { throw "Commande inconnue : $Task. Utiliser help." }
Invoke-Py -Arguments $commands[$Task]
