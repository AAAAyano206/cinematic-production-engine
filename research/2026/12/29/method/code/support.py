from data import measure
import numpy as np

def support(seed,n=384):
    # Independent random permutation of Chebyshev strata, with randomized within-bin positions.
    rng=np.random.default_rng(seed)
    a,b,c=[np.cos(np.pi*(rng.permutation(n)+rng.random(n))/n) for _ in range(3)]
    return [measure((1+.2*x,1+.2*y,18+9*z),4800) for x,y,z in zip(a,b,c)]
