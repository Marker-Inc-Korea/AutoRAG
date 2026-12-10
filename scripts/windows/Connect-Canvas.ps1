param([string]$School, [string]$MinSyncDir, [string]$SummaryFile)
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSHOME 'Modules\Microsoft.PowerShell.Security\Microsoft.PowerShell.Security.psd1') -ErrorAction Stop
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[Windows.Forms.Application]::EnableVisualStyles()
$base = Join-Path $env:LOCALAPPDATA 'AutoRAG-Canvas'
[IO.Directory]::CreateDirectory($base) | Out-Null
$settingsFile = Join-Path $base 'connection.json'
if (!$School -and (Test-Path -LiteralPath $settingsFile)) {
    $School = (Get-Content -Raw -Encoding UTF8 -LiteralPath $settingsFile | ConvertFrom-Json).origin
}
$form = [Windows.Forms.Form]::new()
$form.Text = 'AutoRAG · Canvas LMS'
$form.ClientSize = [Drawing.Size]::new(510, 389)
$form.StartPosition = 'CenterScreen'
$form.FormBorderStyle = 'FixedDialog'
$form.MaximizeBox = $false
$form.Font = [Drawing.Font]::new('Malgun Gothic',10)
function Add-Control($control, $x, $y, $w, $h, $text) {
    $control.SetBounds($x,$y,$w,$h)
    $control.Text=$text
    $form.Controls.Add($control)
    return $control
}
$heading = Add-Control ([Windows.Forms.Label]::new()) 24 18 460 28 'Canvas 계정 연결'
$heading.Font = [Drawing.Font]::new('Malgun Gothic',15,[Drawing.FontStyle]::Bold)
$null = Add-Control ([Windows.Forms.Label]::new()) 24 59 115 24 '학교 Canvas 주소'
$originBox = Add-Control ([Windows.Forms.TextBox]::new()) 150 56 330 28 $School
$null = Add-Control ([Windows.Forms.Label]::new()) 24 101 115 24 '개인 액세스 토큰'
$tokenBox = Add-Control ([Windows.Forms.TextBox]::new()) 150 98 330 28 ''
$tokenBox.UseSystemPasswordChar = $true
$null = Add-Control ([Windows.Forms.Label]::new()) 24 145 115 25 '연결할 앱'
$appBox = Add-Control ([Windows.Forms.ComboBox]::new()) 150 141 330 28 ''
$appBox.DropDownStyle = 'DropDownList'
[void]$appBox.Items.AddRange(@('Codex','Claude Code'))
$appBox.SelectedIndex=0
$null = Add-Control ([Windows.Forms.Label]::new()) 24 190 125 25 '제출 폴더 (선택)'
$folder = Add-Control ([Windows.Forms.TextBox]::new()) 150 185 245 28 ''
$folder.ReadOnly=$true
$browse = Add-Control ([Windows.Forms.Button]::new()) 405 183 75 30 '선택'
$browse.Add_Click({
    $dialog=[Windows.Forms.FolderBrowserDialog]::new()
    $dialog.Description='제출 파일 후보를 찾을 폴더'
    if($dialog.ShowDialog($form) -eq 'OK'){$folder.Text=$dialog.SelectedPath}
    $dialog.Dispose()
})
$status = Add-Control ([Windows.Forms.Label]::new()) 24 237 464 70 '현재 수강 중인 과목을 자동으로 찾습니다. 토큰은 이 Windows 사용자 계정으로 암호화해 저장합니다.'
$button = Add-Control ([Windows.Forms.Button]::new()) 326 321 154 41 '계정 연결'
$form.AcceptButton=$button
$script:busy=$false
$form.Add_FormClosing({param($sender,$eventArgs) if($script:busy){$eventArgs.Cancel=$true}})
$button.Add_Click({
    if ($button.Text -eq '닫기') { $form.Close(); return }
    if ($script:busy) { return }
    $resultFile = Join-Path $base ([guid]::NewGuid().ToString()+'.json')
    $log = $resultFile+'.log'
    $errors = $resultFile+'.err'
    try {
        $uri = [uri]$originBox.Text.Trim()
        if (!$uri.IsAbsoluteUri -or $uri.Scheme -ne 'https' -or $uri.UserInfo) {throw '학교 Canvas의 HTTPS 주소를 입력하세요.'}
        if (!$tokenBox.Text.Trim()) {throw 'Canvas 토큰을 이 창에 입력하세요.'}
        $script:busy=$true
        $button.Enabled=$false
        $repo=(Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
        $node=(Get-Command node.exe -ErrorAction Stop).Source
        if ($appBox.SelectedIndex -eq 0) {
            $appCmd=Get-Command codex.exe,codex.cmd -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Source
            if(!$appCmd) {
                $pkg=Get-AppxPackage -Name OpenAI.Codex | Select-Object -First 1
                if($pkg){$appCmd=Join-Path $pkg.InstallLocation 'app\resources\codex.exe'}
            }
        } else {$appCmd=Get-Command claude.exe,claude.cmd -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Source}
        if(!$appCmd -or !(Test-Path -LiteralPath $appCmd)){throw '선택한 앱의 CLI를 찾을 수 없습니다.'}
        if(!(Test-Path -LiteralPath (Join-Path $repo 'node_modules\@modelcontextprotocol\client'))) {
            $status.Text='AutoRAG 의존성을 준비하고 있습니다.'
            $form.Refresh()
            $bun = Get-Command bun.exe -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Source
            if(!$bun){$bun=Join-Path $env:USERPROFILE '.bun\bin\bun.exe'}
            $install=Start-Process $bun -ArgumentList 'install --frozen-lockfile' -WorkingDirectory $repo -WindowStyle Hidden -PassThru
            while(!$install.HasExited){[Windows.Forms.Application]::DoEvents();Start-Sleep -Milliseconds 200}
            if($install.ExitCode -ne 0){throw 'AutoRAG 의존성 설치에 실패했습니다.'}
        }
        $env:CANVAS_BASE_URL=$uri.GetLeftPart([UriPartial]::Authority)
        $env:CANVAS_TOKEN=$tokenBox.Text.Trim()
        $encrypted=ConvertFrom-SecureString (ConvertTo-SecureString $env:CANVAS_TOKEN -AsPlainText -Force)
        $tokenBox.Clear()
        $env:CANVAS_CONNECTION_RESULT=$resultFile
        $env:CANVAS_DOCUMENT_ROOT=$folder.Text
        $argsLine='"'+(Join-Path $repo 'scripts\canvas\connect.mjs')+'"'
        if($MinSyncDir){$argsLine+=' "--minsync-dir='+$MinSyncDir+'"'}
        if($SummaryFile){$argsLine+=' --verify "--summary='+$SummaryFile+'"'}
        $task=Start-Process $node -ArgumentList $argsLine -WorkingDirectory $repo -WindowStyle Hidden -PassThru -RedirectStandardOutput $log -RedirectStandardError $errors
        Remove-Item Env:CANVAS_TOKEN
        $status.Text='계정을 확인하고 수강 과목을 찾고 있습니다.'
        while(!$task.HasExited) {
            [Windows.Forms.Application]::DoEvents()
            if(Test-Path -LiteralPath $log){
                $last=@(Get-Content -Tail 8 -Encoding UTF8 -LiteralPath $log | Where-Object {$_ -match '자동으로 찾은 수강 과목 수'})
                if($last){$status.Text=$last[-1].ToString()+' · 자료와 평가 기준을 준비하고 있습니다.'}
            }
            Start-Sleep -Milliseconds 250
        }
        if($task.ExitCode -ne 0 -or !(Test-Path -LiteralPath $resultFile)){
            $detail=Get-Content -Raw -Encoding UTF8 -LiteralPath $errors
            if(!$detail){$detail='과목 자료를 준비하지 못했습니다. 학교 API 접근 권한을 확인하세요.'}
            throw $detail
        }
        $prepared=Get-Content -Raw -Encoding UTF8 -LiteralPath $resultFile | ConvertFrom-Json
        $run=Join-Path $PSScriptRoot 'Start-CanvasMcp.ps1'
        $launcher=Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
        $serverArgs=@($launcher,'-NoLogo','-NoProfile','-NonInteractive','-ExecutionPolicy','RemoteSigned','-File',$run)
        if($appBox.SelectedIndex -eq 0){ & $appCmd mcp add autorag-canvas -- @serverArgs | Out-Null }
        else { & $appCmd mcp add --transport stdio --scope user autorag-canvas -- @serverArgs | Out-Null }
        if($LASTEXITCODE -ne 0){throw 'MCP 등록에 실패했습니다. 선택한 앱의 MCP 설정을 확인하세요.'}
        $newSettings=@{root=$prepared.root;origin=$prepared.origin;node=$node;credential=$encrypted}|ConvertTo-Json
        $next=$resultFile+'.new'
        [IO.File]::WriteAllText($next,$newSettings)
        if(Test-Path -LiteralPath $settingsFile){[IO.File]::Replace($next,$settingsFile,$null)}else{[IO.File]::Move($next,$settingsFile)}
        [IO.File]::WriteAllText((Join-Path $prepared.root 'materials-refreshed'),[DateTime]::UtcNow.ToString('o'))
        $status.Text=('연결 완료 · 수강 과목 '+$prepared.courseCount+'개. '+$appBox.SelectedItem+'에서 새 채팅을 열어 이번 주 과제를 물어보세요.')
        if($SummaryFile -and (Test-Path -LiteralPath $SummaryFile)){
            $audit=Get-Content -Raw -Encoding UTF8 -LiteralPath $SummaryFile | ConvertFrom-Json
            $audit | Add-Member -NotePropertyName registeredHost -NotePropertyValue $appBox.SelectedItem -Force
            [IO.File]::WriteAllText($SummaryFile,($audit | ConvertTo-Json -Depth 8))
        }
        $button.Text='닫기'
        $button.DialogResult='OK'
        $form.AcceptButton=$null
    } catch {
        $status.Text=$_.Exception.Message
    } finally {
        Remove-Item Env:CANVAS_TOKEN,Env:CANVAS_CONNECTION_RESULT -ErrorAction SilentlyContinue
        $script:busy=$false
        $button.Enabled=$true
        foreach($path in @($resultFile,$log,$errors)){if(Test-Path -LiteralPath $path){[IO.File]::Delete($path)}}
    }
})
[void]$form.ShowDialog()
$form.Dispose()
