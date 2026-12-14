param([string]$MinSyncDir)
$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)
Set-Location -LiteralPath (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
if(!$MinSyncDir){
    $env:CANVAS_QA_BIN_ROOT=Join-Path $env:LOCALAPPDATA 'AutoRAG-Canvas\tools'
    node --input-type=module -e "import {ensureMinSyncBinary} from './src/minsync/installer.ts'; await ensureMinSyncBinary({root:process.env.CANVAS_QA_BIN_ROOT})"
    if($LASTEXITCODE){exit $LASTEXITCODE}
    $MinSyncDir=Join-Path $env:CANVAS_QA_BIN_ROOT '.autorag\bin'
}
$env:Path=$MinSyncDir+';'+$env:Path
$env:CANVAS_DEMO_CODEX=Get-Command codex.exe -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Source
if(!$env:CANVAS_DEMO_CODEX){
    $pkg=Get-AppxPackage -Name OpenAI.Codex | Select-Object -First 1
    if($pkg){$env:CANVAS_DEMO_CODEX=Join-Path $pkg.InstallLocation 'app\resources\codex.exe'}
}
Write-Host '가상 수업을 준비합니다. 학교 계정은 사용하지 않습니다.'
node scripts/manual-qa/run-qa-canvas.mjs --record
if($LASTEXITCODE){Read-Host '오류 메시지를 확인한 후 Enter를 누르세요'}
