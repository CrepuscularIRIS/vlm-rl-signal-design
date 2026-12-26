"""One independent 3D patch per input row. One output position per convolution."""
import torch
from torch.nn import functional as F
def patch_to_linear(net):
    embed=net.model.visual.patch_embed
    p=embed.proj
    assert p.kernel_size==p.stride and p.padding==(0,0,0) and p.dilation==(1,1,1) and p.groups==1
    assert p.kernel_size==(embed.temporal_patch_size,embed.patch_size,embed.patch_size)
    weight=p.weight.flatten(1)
    def project(hidden_states):
        assert hidden_states.ndim==2 and hidden_states.shape[1]==weight.shape[1]
        return F.linear(hidden_states.to(weight.dtype),weight,p.bias)
    embed.forward=project
