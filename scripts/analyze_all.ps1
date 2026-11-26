# Runs every detector and builds the reports. Run after run_all.ps1 has finished.
param([int[]]$Seeds = @(0, 1, 2, 3, 4))
$ErrorActionPreference = "Stop"
$s = $Seeds -join " "
foreach ($l in "dark_palace_clean", "plates_clean", "box_clean") {
    python -m eval.signal_ablation --level $l --seed 0
}
Invoke-Expression "python -m eval.detect_flaws --seeds $s"
Invoke-Expression "python -m eval.detect_flaws --seeds $s --greedy"
Invoke-Expression "python -m eval.detect_plate_flaws --seeds $s"
Invoke-Expression "python -m eval.detect_box_flaws --seeds $s"
python -m eval.make_report
Write-Host "reports: results\level1_report.md, level2_report.md, level3_report.md"
