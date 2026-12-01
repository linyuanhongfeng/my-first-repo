@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title CrashFever 专项翻译 · 统一管理台

rem ==================================================================
rem  编码约定：本文件必须是 UTF-8(无 BOM)。中文直接写在这里即可。
rem  严禁在本文件中加入 chcp 命令：cmd 会把批处理文件按读取时刻的
rem  代码页解析，中途切换代码页会让解析位置错位，从而出现
rem  "'et' 不是内部或外部命令" 之类的乱码报错。
rem ==================================================================

echo ============================================================
echo   CrashFever 专项翻译 · 统一管理台
echo ============================================================
echo.

set "VENV=%~dp0.venv"
set "CFUI=%VENV%\Scripts\cf-ui.exe"
set "HOST=127.0.0.1"
set "PORT=8765"

if exist "%CFUI%" goto run_server

echo [INFO] 未找到 .venv\Scripts\cf-ui.exe，先执行 uv sync 安装依赖...
where uv >nul 2>nul
if errorlevel 1 (
    echo [ERROR] 未找到 uv 命令，请先安装 uv，或在 .venv 里执行 pip install -e ".[dev]"
    echo [HINT]  安装 uv：https://docs.astral.sh/uv/getting-started/installation/
    pause
    exit /b 1
)

uv sync --extra dev
if errorlevel 1 (
    echo [ERROR] uv sync 失败，请检查网络或依赖。
    pause
    exit /b 1
)

:run_server
echo [INFO] 启动服务：绑定 %HOST%，端口 %PORT%。
echo [INFO] 启动后请在浏览器打开 http://%HOST%:%PORT%/ ；关闭本窗口或按 Ctrl+C 停止服务。
echo.

if exist "%CFUI%" goto run_exe

echo [INFO] 仍未见 cf-ui.exe，改用模块方式启动...
"%VENV%\Scripts\python.exe" -m cf_translate.ui_server --host %HOST% --port %PORT%
set "RC=%ERRORLEVEL%"
goto done

:run_exe
"%CFUI%" --host %HOST% --port %PORT%
set "RC=%ERRORLEVEL%"

:done
echo.
if not "%RC%"=="0" echo [ERROR] 服务异常退出（退出码 %RC%），请结合上面的报错信息排查。
echo 服务已退出。
echo.
pause
exit /b %RC%