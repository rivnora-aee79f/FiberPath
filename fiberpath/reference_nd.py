"""Minimal NumPy/SciPy equivalents of the vc_reader calls used in the pinned benchmark.
No effect on the standalone tracker. No other modes are implemented.
"""
import numpy as np
from scipy import ndimage as ndi

def sample_array(values,points,*,order=1,boundary="zeros",fill=0):
    p=np.asarray(points,dtype=np.float32)
    modes={'zeros':'grid-constant','constant':'constant','border':'nearest'}
    if order!=1:raise NotImplementedError
    return ndi.map_coordinates(values,np.moveaxis(p,-1,0),order=1,output=np.float32,mode=modes[boundary],cval=fill,prefilter=False)
def label_components(mask,*,connectivity):
    if connectivity!=26 or mask.ndim!=3:raise NotImplementedError
    return ndi.label(mask,np.ones((3,3,3),np.uint8))
def fill_holes(mask):
    return ndi.binary_fill_holes(mask)
class Morphology:
    def __init__(self,method,*,radius,footprint):
        if radius!=1 or footprint!='cube' or method not in ['dilate','erode']:raise NotImplementedError
        self.op=ndi.maximum_filter if method=='dilate' else ndi.minimum_filter
    def __call__(self,image):
        return self.op(image,size=(1,3,3,3),mode='nearest')
def infer_with_tta(*args,**kw):
    raise NotImplementedError("The reference experiment uses the default no-mirroring AFV setting")

