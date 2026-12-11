# Real browser screenshots of the Streamlit dashboard: headless Microsoft Edge driven over the
# Chrome DevTools Protocol. Usage: capture_dashboard.ps1 -OutDir <folder>
param([string]$OutDir, [int]$Width = 1440, [int]$Height = 1250, [double]$Scale = 2)

$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force $OutDir | Out-Null
$profileDir = Join-Path $env:TEMP "edge-cdp-profile-roster"
$edge = "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe"
$port = 9333
$proc = Start-Process $edge -ArgumentList @("--headless=new", "--remote-debugging-port=$port", "--user-data-dir=$profileDir",
    "--window-size=$Width,$Height", "--hide-scrollbars", "--no-first-run", "--disable-extensions", "about:blank") -PassThru

try {
    $targets = $null
    for ($i = 0; $i -lt 40 -and -not $targets; $i++) {
        Start-Sleep -Milliseconds 250
        try { $targets = Invoke-RestMethod "http://127.0.0.1:$port/json/list" } catch {}
    }
    $page = $targets | Where-Object { $_.type -eq 'page' } | Select-Object -First 1
    $ws = New-Object System.Net.WebSockets.ClientWebSocket
    $ws.Options.KeepAliveInterval = [TimeSpan]::FromSeconds(30)
    $ws.ConnectAsync([Uri]$page.webSocketDebuggerUrl, [Threading.CancellationToken]::None).Wait()
    $script:id = 0

    function Invoke-Cdp([string]$method, $params = @{}) {
        $script:id++
        $msg = @{ id = $script:id; method = $method; params = $params } | ConvertTo-Json -Depth 10 -Compress
        $bytes = [Text.Encoding]::UTF8.GetBytes($msg)
        $ws.SendAsync([ArraySegment[byte]]::new($bytes), 'Text', $true, [Threading.CancellationToken]::None).Wait()
        while ($true) {
            $ms = New-Object IO.MemoryStream
            $buf = New-Object byte[] 1048576
            do {
                $r = $ws.ReceiveAsync([ArraySegment[byte]]::new($buf), [Threading.CancellationToken]::None).Result
                $ms.Write($buf, 0, $r.Count)
            } while (-not $r.EndOfMessage)
            $text = [Text.Encoding]::UTF8.GetString($ms.ToArray())
            $obj = $text | ConvertFrom-Json
            if ($obj.id -eq $script:id) {
                if ($obj.error) { throw "$method failed: $($obj.error.message)" }
                return $obj.result
            }
        }
    }

    function Wait-Idle([int]$maxSec = 60) {
        # Streamlit shows a status widget while a script run is in progress; wait until it is gone twice in a row.
        $js = "!!document.querySelector('[data-testid=""stStatusWidget""]') || !document.querySelector('[data-testid=""stSidebar""] label')"
        $quiet = 0
        for ($i = 0; $i -lt $maxSec * 2 -and $quiet -lt 4; $i++) {
            Start-Sleep -Milliseconds 500
            $busy = (Invoke-Cdp 'Runtime.evaluate' @{ expression = $js; returnByValue = $true }).result.value
            if ($busy) { $quiet = 0 } else { $quiet++ }
        }
        Start-Sleep -Seconds 2   # let Plotly finish its draw transition
    }

    Invoke-Cdp 'Emulation.setDeviceMetricsOverride' @{ width = $Width; height = $Height; deviceScaleFactor = $Scale; mobile = $false } | Out-Null
    Invoke-Cdp 'Page.enable' | Out-Null
    Invoke-Cdp 'Page.navigate' @{ url = 'http://localhost:8501/' } | Out-Null
    Start-Sleep -Seconds 4
    Wait-Idle 90

    $pages = @(
        @{ key = '1 '; file = '1_overview.png' },
        @{ key = '2 '; file = '2_forecast.png' },
        @{ key = '3 '; file = '3_requirement.png' },
        @{ key = '4 '; file = '4_roster.png' },
        @{ key = '5 '; file = '5_whatif.png' },
        @{ key = '6 '; file = '6_data.png' }
    )
    foreach ($p in $pages) {
        $click = "(() => { const l = [...document.querySelectorAll('[data-testid=""stSidebar""] label')].find(x => x.innerText.trim().startsWith('$($p.key)')); if (!l) return 'missing'; l.click(); return l.innerText; })()"
        $label = (Invoke-Cdp 'Runtime.evaluate' @{ expression = $click; returnByValue = $true }).result.value
        Start-Sleep -Seconds 2
        Wait-Idle 90
        $shot = Invoke-Cdp 'Page.captureScreenshot' @{ format = 'png' }
        $path = Join-Path $OutDir $p.file
        [IO.File]::WriteAllBytes($path, [Convert]::FromBase64String($shot.data))
        "{0} -> {1} ({2:N0} KB)" -f $label, $path, ((Get-Item $path).Length / 1KB)
    }
}
finally {
    if ($ws) { $ws.Dispose() }
    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
    # stop only the headless Edge processes that use this script's own profile folder
    Get-CimInstance Win32_Process -Filter "Name='msedge.exe'" | Where-Object { $_.CommandLine -like '*edge-cdp-profile-roster*' } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
}
