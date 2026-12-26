import os
import sys

# tests/ から rsmi パッケージ（002_experiments/rsmi）を import できるようにする
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
