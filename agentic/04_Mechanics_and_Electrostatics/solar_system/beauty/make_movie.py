"""Assemble rendered frames into an MP4 and a GIF:  python beauty/make_movie.py NAME [FPS]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import write_movie

write_movie(sys.argv[1], fps=int(sys.argv[2]) if len(sys.argv) > 2 else 24)
print("written", sys.argv[1])
