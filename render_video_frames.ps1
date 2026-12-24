# Renders the deck (PowerPoint) and three dashboard views (Edge) to 1920x1080 PNG frames for build_video_v6.py.
$root = $PSScriptRoot
$out = Join-Path $root "results\_video_frames"
New-Item -ItemType Directory -Force $out | Out-Null
$pp = New-Object -ComObject PowerPoint.Application
$others = $pp.Presentations.Count
$deck = $pp.Presentations.Open((Join-Path $root "CHRONOS_STEEL_v6_IEDC_Summit_2026.pptx"), -1, 0, 0)
foreach ($s in $deck.Slides) { $s.Export((Join-Path $out ("slide_{0:00}.png" -f $s.SlideIndex)), "PNG", 1920, 1080) }
$deck.Close()
if ($others -eq 0) { $pp.Quit() }

$views = @(
  @{ frame = "demo_1.png"; hash = "day=2018-11-22&budget=1.5"; narration = "Here is the operator replay. It opens in any browser, with no network. The top line is demand. Orange marks a warning, and blue marks the start of a sustained peak. On the twenty second of November the risk crosses the cutoff at eight o'clock, forty five minutes before the peak. With a budget of one and a half alerts a day, sixteen of the twenty peaks in November and December are warned in advance." },
  @{ frame = "demo_2.png"; hash = "day=2018-11-27&budget=1.5"; narration = "Not every peak is caught, and the replay does not hide that. On the twenty seventh of November, the morning alert came ninety minutes ahead. That is outside our one hour window, so we count the peak as missed. The afternoon peak gets fifteen minutes of notice." },
  @{ frame = "demo_3.png"; hash = "day=2018-11-27&budget=3"; narration = "Now move the alert budget to three a day. The morning peak is caught as well, and the total rises to eighteen of twenty. But the number of alerts almost doubles, from ninety one to one hundred and eighty. The operator can see that trade before choosing." })
$edge = "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe"
$page = ([Uri](Join-Path $root "results\command_center.html")).AbsoluteUri
$profile_ = Join-Path $env:TEMP "chronos_edge_frames"
foreach ($v in $views) {
  $png = Join-Path $out $v.frame
  Start-Process $edge -Wait -ArgumentList "--headless=new", "--disable-gpu", "--hide-scrollbars", "--user-data-dir=`"$profile_`"",
    "--window-size=1600,900", "--force-device-scale-factor=1.2", "--virtual-time-budget=3000", "--screenshot=`"$png`"", "`"$page#$($v.hash)`""
}
@{ after_slide = 5; views = @($views | ForEach-Object { @{ frame = $_.frame; narration = $_.narration } }) } |
  ConvertTo-Json -Depth 4 | Set-Content (Join-Path $out "demo.json") -Encoding utf8NoBOM
Get-ChildItem $out | Measure-Object | ForEach-Object { "$($_.Count) files in $out" }
