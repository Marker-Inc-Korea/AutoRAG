function Save-LocalProfile($path, $data) {
    $temp = Join-Path ([IO.Path]::GetDirectoryName($path)) ([guid]::NewGuid().ToString()+'.tmp')
    try {
        [IO.File]::WriteAllText($temp, ($data | ConvertTo-Json))
        if ([IO.File]::Exists($path)) {
            [IO.File]::Replace($temp, $path, [System.Management.Automation.Language.NullString]::Value)
        } else {
            [IO.File]::Move($temp, $path)
        }
    } finally { if ([IO.File]::Exists($temp)) { [IO.File]::Delete($temp) } }
}
function Get-CanvasHostCommand($appName) {
    if ($appName -eq 'Codex') {
        $cmd=Get-Command codex.exe,codex.cmd -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Source
        if(!$cmd) {
            $pkg=Get-AppxPackage -Name OpenAI.Codex | Select-Object -First 1
            if($pkg){$cmd=Join-Path $pkg.InstallLocation 'app\resources\codex.exe'}
        }
    } else {$cmd=Get-Command claude.exe,claude.cmd -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Source}
    if(!$cmd -or !(Test-Path -LiteralPath $cmd)){throw '선택한 앱의 CLI를 찾을 수 없습니다.'}
    return $cmd
}
function Register-CanvasAccount($appName,$appCmd,$prepared,$node,$encrypted,$profilePath) {
    $run=Join-Path $PSScriptRoot 'Start-CanvasMcp.ps1'
    $launcher=Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
    $serverArgs=@($launcher,'-NoLogo','-NoProfile','-NonInteractive','-ExecutionPolicy','RemoteSigned','-File',$run)
    if($appName -eq 'Codex'){ & $appCmd mcp add autorag-canvas -- @serverArgs | Out-Null }
    else { & $appCmd mcp add --transport stdio --scope user autorag-canvas -- @serverArgs | Out-Null }
    if($LASTEXITCODE -ne 0){throw 'MCP 등록에 실패했습니다. 선택한 앱의 MCP 설정을 확인하세요.'}
    [IO.File]::WriteAllText((Join-Path $prepared.root 'materials-refreshed'),[DateTime]::UtcNow.ToString('o'))
    Save-LocalProfile $profilePath @{root=$prepared.root;origin=$prepared.origin;node=$node;credential=$encrypted}
}
