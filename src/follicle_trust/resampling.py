"""Binary round-trip resampling on the native grid."""
import numpy as np
from scipy import ndimage as ndi

def fit(a,shape):
 out=np.zeros(shape,dtype=a.dtype); s=tuple(slice(0,min(x,y)) for x,y in zip(a.shape,shape)); out[s]=a[s]; return out
def rt(source,factor,order):
 low=ndi.zoom(source,zoom=np.repeat(1/factor,3),order=order,mode="nearest")
 return fit(ndi.zoom(low,zoom=np.repeat(factor,3),order=order,mode="nearest"),source.shape)
