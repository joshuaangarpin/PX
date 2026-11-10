@echo off
cd /d "%~dp0"
(
echo == where py / python ==
where py
where python
echo == py -0p ==
py -0p
echo == py -3 ==
py -3 -c "import sys;print(sys.executable)"
py -3 -c "import numpy;print(numpy.__version__)"
echo == python ==
python -c "import sys;print(sys.executable)"
python -c "import numpy;print(numpy.__version__)"
) > diagnostico_python.txt 2>&1
