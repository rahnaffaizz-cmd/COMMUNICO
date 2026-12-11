@echo off
rem Memasang COMUNICO untuk pengguna ini saja, jadi tidak butuh hak admin.
setlocal
title Memasang COMUNICO
set "ASAL=%~dp0"
set "TUJUAN=%LOCALAPPDATA%\Programs\COMUNICO"

if not exist "%ASAL%python\pythonw.exe" goto belum_ekstrak

rem MediaPipe tidak bisa membaca lokasi yang memuat huruf beraksen atau non-Latin,
rem misalnya nama pengguna "Jose" dengan aksen. Untuk kasus itu dipasang di C:\COMUNICO.
"%ASAL%python\python.exe" -c "import os,sys; sys.exit(0 if os.environ['TUJUAN'].isascii() else 3)"
if errorlevel 3 set "TUJUAN=%SystemDrive%\COMUNICO"

echo.
echo   Memasang COMUNICO, sekitar satu menit. Jangan tutup jendela ini.
echo.
rem %ASAL% berakhir dengan garis miring, jadi titiknya wajib: "C:\x\" dibaca salah oleh robocopy.
robocopy "%ASAL%." "%TUJUAN%" /E /R:1 /W:1 /XD "%ASAL%app\log" /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 goto gagal_salin

powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $t=$env:TUJUAN; $w=New-Object -ComObject WScript.Shell; foreach($d in [Environment]::GetFolderPath('Desktop'),[Environment]::GetFolderPath('Programs')){ $s=$w.CreateShortcut((Join-Path $d 'COMUNICO.lnk')); $s.TargetPath=$t+'\python\pythonw.exe'; $s.Arguments=[char]34+$t+'\app\mulai.py'+[char]34; $s.WorkingDirectory=$t+'\app'; $s.IconLocation=$t+'\app\aset\ikon.ico'; $s.Description='Percakapan dua arah BISINDO'; $s.Save() }"
if errorlevel 1 goto gagal_ikon

echo   Selesai. Buka COMUNICO lewat ikon di Desktop atau Start Menu.
echo   Folder hasil ekstrak ini sudah boleh dihapus.
echo.
if not "%~1"=="/diam" pause
exit /b 0

:belum_ekstrak
echo.
echo   File ZIP-nya belum diekstrak.
echo   Klik kanan file ZIP, pilih "Extract All", lalu jalankan file ini
echo   dari folder hasil ekstraknya.
echo.
pause
exit /b 1

:gagal_salin
echo   Gagal menyalin program. Tutup COMUNICO kalau sedang terbuka, pastikan
echo   ada 1 GB ruang kosong, lalu coba lagi.
echo.
pause
exit /b 1

:gagal_ikon
echo   Program sudah tersalin, tapi ikonnya gagal dibuat. Buka lewat:
echo   "%TUJUAN%\Jalankan COMUNICO.bat"
echo.
pause
exit /b 1
