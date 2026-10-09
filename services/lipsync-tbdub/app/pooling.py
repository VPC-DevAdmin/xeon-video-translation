"""Exact separable square dilation for bounded GPU diagnostic masks."""
def dilate(value, kernel):
    import torch.nn.functional as F
    if kernel<1 or kernel%2==0:raise ValueError('Dilation requires an odd kernel')
    vertical=F.max_pool2d(value,(kernel,1),stride=1,padding=(kernel//2,0))
    return F.max_pool2d(vertical,(1,kernel),stride=1,padding=(0,kernel//2))
