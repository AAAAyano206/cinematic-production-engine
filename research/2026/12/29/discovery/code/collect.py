from design import *
import time
if __name__=='__main__':
    start=time.monotonic()
    rows=[public(t,193600+j*101+i)for j in range(4) for i,t in enumerate(DEV)]
    write(ROOT/'results/source.json',dict(rows=rows,seconds=time.monotonic()-start,calls=472*len(rows)))
