import sys
from pathlib import Path

# Cho phép import module.py/jepa.py khi chạy pytest từ thư mục tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
