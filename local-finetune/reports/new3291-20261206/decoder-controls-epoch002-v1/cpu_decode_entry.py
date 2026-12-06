"""One-off runner: bound native OpenCV threads before invoking the unchanged decoder."""
from pathlib import Path
import runpy
import sys
import cv2
cv2.setNumThreads(1)
script=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(script.parent))
sys.argv=[str(script),*sys.argv[2:]]
print('OpenCV threads:',cv2.getNumThreads(),flush=True)
runpy.run_path(str(script),run_name='__main__')
