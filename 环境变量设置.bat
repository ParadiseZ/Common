@echo off
setlocal

:: 指定要添加的路径
set "py3_12_7=Z:\Program\python\;Z:\Program\python\Scripts\"

:: 获取当前 PATH 环境变量
set "current_path=%PATH%"

:: 检查是否已经包含该路径
echo %current_path% | find /i "%py3_12_7%" >nul
if errorlevel 1 (
    :: 如果不包含，添加到 PATH 中
    setx /M PATH "%py3_12_7%;%current_path%"
    echo 路径已成功添加到环境变量。
) else (
    echo 该路径已经存在于环境变量中。
)

endlocal
pause