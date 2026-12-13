@echo off
chcp 65001 > nul
cd /d %~dp0..
echo ========================================================
echo 日本株 テクニカル定量スコアリング＆精度検証 日次実行
echo ========================================================
python run_daily.py --refresh
if %ERRORLEVEL% NEQ 0 (
    echo エラーが発生しました。終了コード: %ERRORLEVEL%
    pause
    exit /b %ERRORLEVEL%
)
start "" "%~dp0..\outputs\latest_dashboard.html"
echo 完了しました。
