@echo off
rem Menjalankan COMUNICO langsung dari folder ini, tanpa dipasang.
rem Pilihan tambahan ikut diteruskan, misalnya:  "Jalankan COMUNICO.bat" --kamera 1
if not exist "%~dp0python\pythonw.exe" goto belum_ekstrak
start "" "%~dp0python\pythonw.exe" "%~dp0app\mulai.py" %*
exit /b 0

:belum_ekstrak
echo File ZIP-nya belum diekstrak. Klik kanan file ZIP, pilih "Extract All",
echo lalu jalankan file ini dari folder hasil ekstraknya.
pause
exit /b 1
