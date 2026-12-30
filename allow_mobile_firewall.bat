@echo off
chcp 65001 >nul
echo === Aether Frontier AI: スマホ接続用ファイアウォール許可 (TCP 7860 / プライベートWi-Fiのみ) ===
net session >nul 2>&1
if %errorlevel% neq 0 (
    echo 管理者権限の確認ダイアログを開きます...
    powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b
)
netsh advfirewall firewall delete rule name="Aether Frontier AI (TCP 7860)" >nul 2>&1
netsh advfirewall firewall add rule name="Aether Frontier AI (TCP 7860)" dir=in action=allow protocol=TCP localport=7860 profile=private
if %errorlevel% equ 0 (
    echo [OK] プライベートネットワーク（自宅Wi-Fi）からのポート 7860 接続を許可しました！
    echo スマホのブラウザで http://192.168.150.32:7860 を開いてください。
) else (
    echo [ERROR] ルールの追加に失敗しました。
)
pause
