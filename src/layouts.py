"""Draw and freeze one valid starting layout from its scenario seed."""
import numpy as np

def scenario(seed):
    rng=np.random.default_rng(seed)
    return {"seed":int(seed),"cube_xy_m":[float(rng.uniform(-.086,-.060)),float(rng.uniform(-.030,.019))],
            "target_xy_m":[float(rng.uniform(.103,.133)),float(rng.uniform(-.015,.028))]}

