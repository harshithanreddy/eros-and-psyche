# Trains everything needed for the final results: 10 environments x seeds, plus the Psyche-alone baselines
# and the Level 3 box-disabled counterfactual runs.
#
# Safe to stop and restart: any run whose summary.json already exists is skipped.
# Each run uses ONE CPU thread, so you can run several terminals in parallel on different seeds:
#     .\scripts\run_all.ps1 -Seeds 0,1        (terminal 1)
#     .\scripts\run_all.ps1 -Seeds 2,3        (terminal 2)
#     .\scripts\run_all.ps1 -Seeds 4          (terminal 3)
# Rough time on one core: ~5 min per 1.2M-step run, ~2.5 min per alone run; ~6-7 hours for 5 seeds in total.
param([int[]]$Seeds = @(0, 1, 2, 3, 4))
$ErrorActionPreference = "Stop"

function Train($level, $seed, $tag, $extra) {
    $done = "results\$level$tag\seed$seed\summary.json"
    if (Test-Path $done) { Write-Host "skip   $level$tag seed $seed"; return }
    Write-Host "train  $level$tag seed $seed  $(Get-Date -Format HH:mm:ss)"
    python -m train.ppo_independent --level $level --seed $seed $extra
    if ($LASTEXITCODE -ne 0) { throw "training failed: $level$tag seed $seed" }
}

$pair  = @("--steps", "1200000", "--warmstart-frac", "0.4")
$pair2 = $pair + @("--explore-starts", "0.3")          # Level 2 only (softlock recovery test)
$alone = @("--steps", "600000", "--psyche-alone")
$l1 = "dark_palace_clean", "dark_palace_solo", "dark_palace_shortcut"
$l2 = "plates_clean", "plates_bypass", "plates_unsolvable", "plates_softlock"
$l3 = "box_clean", "box_nolever", "box_exploit"

foreach ($s in $Seeds) {
    foreach ($l in $l1) { Train $l $s ""        $pair;  Train $l $s "__alone" $alone }
    foreach ($l in $l2) { Train $l $s ""        $pair2; Train $l $s "__alone" $alone }
    foreach ($l in $l3) { Train $l $s ""        $pair }
    # Level 3 counterfactual: box_exploit has the same grid as box_clean, so it reuses box_clean's run
    Train "box_clean"   $s "__nobox" ($pair + @("--box-disabled"))
    Train "box_nolever" $s "__nobox" ($pair + @("--box-disabled"))
}
Write-Host "all training done"
