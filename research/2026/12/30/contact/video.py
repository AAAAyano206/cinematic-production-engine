"""Use the same 120 Hz H.264 settings without a raw frame pipe."""
def writer(filename,w,h):
    import av
    import numpy as np
    class Stream:
        def __init__(self):
            self.fp=av.open(str(filename),'w')
            self.enc=self.fp.add_stream('libx264',rate=120)
            self.enc.width=w
            self.enc.height=h
            self.enc.pix_fmt='yuv420p'
            self.enc.options={'preset':'veryfast','crf':'16','threads':'3'}
            self.stdin=self
            self.count=0
        def write(self,u):
            f=av.VideoFrame.from_ndarray(np.frombuffer(u,np.uint8).reshape(h,w,3),format='rgb24')
            f.pts=self.count
            self.count+=1
            for packet in self.enc.encode(f):self.fp.mux(packet)
        def close(self):
            for packet in self.enc.encode():self.fp.mux(packet)
            self.fp.close()
        def wait(self):return int(self.count!=480)
    return Stream()
