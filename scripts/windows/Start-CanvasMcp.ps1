param([switch]$RefreshCache)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)
$OutputEncoding=[Console]::OutputEncoding
Import-Module (Join-Path $PSHOME 'Modules\Microsoft.PowerShell.Security\Microsoft.PowerShell.Security.psd1') -ErrorAction Stop
$settings = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $env:LOCALAPPDATA 'AutoRAG-Canvas\connection.json') | ConvertFrom-Json
$env:AUTORAG_HOME = $settings.root
$env:AUTORAG_CONFIG = Join-Path $settings.root 'config.json'
$config = Get-Content -Raw -Encoding UTF8 -LiteralPath $env:AUTORAG_CONFIG | ConvertFrom-Json
if ($config.datasources.canvas.connector.baseUrl -ne $settings.origin) { throw 'Canvas connection origin changed. Reconnect the account.' }
$env:CANVAS_TOKEN = [Net.NetworkCredential]::new('', (ConvertTo-SecureString $settings.credential)).Password
$env:AUTORAG_MCP_READ_ONLY = '1'
$env:AUTORAG_MCP_AGENT = '0'
$env:AUTORAG_MCP_TOOLS = 'autorag.search_datasource_canvas,autorag.search.files'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$node = $settings.node
$stamp = Join-Path $settings.root 'materials-refreshed'
if ($RefreshCache) {
    $lock = $null
    try {
        $lock = [IO.File]::Open((Join-Path $settings.root 'refresh.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
    } catch [IO.IOException] { exit 0 }
    try {
        & $node (Join-Path $repo 'src\cli\index.ts') lite refresh --method datasources | Out-Null
        if ($LASTEXITCODE -eq 0) { [IO.File]::WriteAllText($stamp, [DateTime]::UtcNow.ToString('o')) }
    } finally { $lock.Dispose() }
    exit $LASTEXITCODE
}
if (!(Test-Path -LiteralPath $stamp) -or (Get-Item -LiteralPath $stamp).LastWriteTimeUtc -lt [DateTime]::UtcNow.AddHours(-4)) {
    $refreshArgs = '-NoProfile -NonInteractive -ExecutionPolicy RemoteSigned -File "' + $PSCommandPath + '" -RefreshCache'
    Start-Process -FilePath powershell.exe -ArgumentList $refreshArgs -WindowStyle Hidden
}
& $node (Join-Path $repo 'src\mcp\index.ts')
exit $LASTEXITCODE
