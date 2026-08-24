# 【配置区：使用相对于 YoloDatasets 的子路径】
$configs = @{
    "1" = @{ Name = "BH3";   SubPath = "BH3\datasets" }
    "2" = @{ Name = "TKFM"; SubPath = "TKFM\datasets" }
    "3" = @{ Name = "交错战线"; SubPath = "JCZX\datasets" }
    # 新增项目示例： "4" = @{ Name = "新项目"; SubPath = "新项目\datasets" }
}

# ============================================================
# YOLO 训练数据切换器 (适配 Common 为工作目录)
# 脚本位置：Common\SwitchData.ps1
# 链接位置：Common\datasets （YOLO代码直接读取 ./datasets）
# 数据位置：../Datasets\项目名\datasets
# ============================================================

# 【1. 获取脚本所在目录（即 Common 的绝对路径）】
$ScriptDir = $PSScriptRoot
if ([string]::IsNullOrEmpty($ScriptDir)) {
    $ScriptDir = Get-Location
}

# 【2. 自动计算上级根目录（Common 的父级）】
$RootDir = Split-Path $ScriptDir -Parent

# 【3. 定义关键路径】
$BaseDataDir = Join-Path $RootDir "Datasets" # 数据总目录（绝对路径）
$CommonLinkDir = Join-Path $ScriptDir "datasets" #软链接目标位置（Common\datasets）

# ------------------------------------------------------------

while ($true) {
    Clear-Host
    Write-Host "================= YOLO 数据切换器 =================" -ForegroundColor Cyan
    Write-Host "  工作目录: $ScriptDir" -ForegroundColor Gray

    $sortedKeys = $configs.Keys | Sort-Object { [int]$_ }
    foreach ($key in $sortedKeys) {
        Write-Host "  $key. $($configs[$key].Name)"
    }
    Write-Host ""
    Write-Host "  0. 退出"
    Write-Host "==================================================" -ForegroundColor Cyan

    $choice = Read-Host "请输入数字并回车"

    if ($choice -eq "0") { break }

    if (-not $configs.ContainsKey($choice)) {
        Write-Host "输入无效，按任意键返回..." -ForegroundColor Red
        Read-Host
        continue
    }

    # 将相对子路径转为绝对路径
    $relativeSubPath = $configs[$choice].SubPath
    $targetPath = Join-Path $BaseDataDir $relativeSubPath
    $projName = $configs[$choice].Name

    # 检查目标数据是否存在
    if (-not (Test-Path $targetPath)) {
        Write-Host "错误：找不到数据目录！" -ForegroundColor Red
        Write-Host "期望路径: $targetPath" -ForegroundColor Yellow
        Write-Host "请确认 Datasets 与 Common 在同一级目录下。" -ForegroundColor Yellow
        Read-Host "按任意键返回"
        continue
    }

    # ---------- 执行软链接切换 ----------
    # 如果 Common\datasets 已存在（无论是文件夹还是链接），先删除
    if (Test-Path $CommonLinkDir) {
        Write-Host "正在删除现有链接或文件夹..." -ForegroundColor Yellow
        # 注意：Remove-Item 删除软链接时只会删除链接本身，不会删源数据，非常安全
        Remove-Item -Path $CommonLinkDir -Force -Recurse
        if (-not $?) {
            Write-Host "删除失败！请以管理员身份运行，或开启Windows开发者模式。" -ForegroundColor Red
            Read-Host
            continue
        }
    }

    # 创建新的目录链接 (Junction)
    Write-Host "正在创建链接..." -ForegroundColor Yellow
    Write-Host "  链接位置: $CommonLinkDir" -ForegroundColor Gray
    Write-Host "  指向数据: $targetPath" -ForegroundColor Gray
    
    # 注意：-ItemType Junction 是目录链接，非常适合数据集
    New-Item -ItemType Junction -Path $CommonLinkDir -Target $targetPath | Out-Null

    if ($?) {
        Write-Host ""
        Write-Host "切换成功！当前数据已切换到：【$projName】" -ForegroundColor Green
        Write-Host "现在 Common\datasets 指向: $targetPath" -ForegroundColor Gray
    } else {
        Write-Host "创建链接失败！请检查权限（需管理员或开发者模式）。" -ForegroundColor Red
        Read-Host
        break
    }

    Write-Host ""
    Write-Host "按任意键退出..." -ForegroundColor Yellow
    Read-Host
    break
}