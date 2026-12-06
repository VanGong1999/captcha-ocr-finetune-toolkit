"""Fixed scientific control: retain dark ink or known red/blue/yellow ink."""
import cv2
import numpy as np
from colors import filter_color

def clean_foreground(image):
    if not isinstance(image,np.ndarray) or image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3:
        raise ValueError('Expected uint8 HxWx3 BGR image')
    keep=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)[:,:,2]<=100
    for color in ['red','blue','yellow']:
        view,_=filter_color(image,color);keep|=np.any(view!=255,axis=2)
    output=np.full_like(image,255);output[keep]=image[keep]
    return output
