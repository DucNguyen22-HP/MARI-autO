$ErrorActionPreference = "Stop"
$py = "d:\MARI-autO\.venv\Scripts\python.exe"
$evalOutDir = "d:\MARI-autO\analysis\eval_extra"
New-Item -ItemType Directory -Force -Path $evalOutDir | Out-Null

function Run-Exp {
    param([string]$Name, [string]$Config, [string]$CkptPath, [string]$EvalJson)
    Write-Host "============================================================"
    Write-Host "[$(Get-Date -Format 'HH:mm:ss')] START: $Name"
    Write-Host "============================================================"
    & $py -m mario_ppo.train --config $Config
    if ($LASTEXITCODE -ne 0) { throw "Train failed for $Name" }

    if (Test-Path $CkptPath) {
        Write-Host "[$(Get-Date -Format 'HH:mm:ss')] EVAL (20 ep, seed 2026): $Name"
        & $py -m mario_ppo.evaluate --ckpt $CkptPath --level 1-1 --episodes 20 --seed 2026 --out $EvalJson
    } else {
        Write-Warning "Checkpoint not found: $CkptPath"
    }
    Write-Host "[$(Get-Date -Format 'HH:mm:ss')] DONE: $Name"
}

Run-Exp -Name "Don 2: Micro-CNN (88k params, 1.0M)" `
    -Config "configs/exp_micro_cnn_1m.yaml" `
    -CkptPath "runs/1-1/exp_micro_cnn_1m/checkpoints/step_001003520.pt" `
    -EvalJson "$evalOutDir/ket-qua-micro-cnn-1m.json"

Run-Exp -Name "Don 3A-1: PPO Collapse (epochs=12, clip=0.5, no target_kl, 500k)" `
    -Config "configs/exp_ppo_collapse_500k.yaml" `
    -CkptPath "runs/1-1/exp_ppo_collapse_500k/checkpoints/step_000503808.pt" `
    -EvalJson "$evalOutDir/ket-qua-ppo-collapse-500k.json"

Run-Exp -Name "Don 3A-2: PPO Rescue (epochs=12, clip=0.5, target_kl=0.015, 500k)" `
    -Config "configs/exp_ppo_rescue_500k.yaml" `
    -CkptPath "runs/1-1/exp_ppo_rescue_500k/checkpoints/step_000503808.pt" `
    -EvalJson "$evalOutDir/ket-qua-ppo-rescue-500k.json"

Run-Exp -Name "Don 3B: Reward Geometry - Coward Mario (w_death=20, w_time=0, 500k)" `
    -Config "configs/exp_reward_coward_500k.yaml" `
    -CkptPath "runs/1-1/exp_reward_coward_500k/checkpoints/step_000503808.pt" `
    -EvalJson "$evalOutDir/ket-qua-reward-coward-500k.json"

Write-Host "============================================================"
Write-Host "[$(Get-Date -Format 'HH:mm:ss')] ALL DEEP EXPERIMENTS FINISHED!"
Write-Host "============================================================"
