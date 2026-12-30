from pathlib import Path
import sys
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d.parent/'2026-12-29-coupled/code'))
import deliver
deliver.base=d
deliver.slow=lambda out:deliver.sp.run(['bash',str(d.parent/'2026-12-29-world/code/conform.sh'),str(out/'normal.mp4'),str(out/'slow.mp4')],check=True)
deliver.grid(sys.argv[2:],d/sys.argv[1])
