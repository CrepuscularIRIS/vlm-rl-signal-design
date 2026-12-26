import torch
import torch.nn.functional as F
# Transform normalized patch inputs in memory. Preserve all question and visual token positions.
def unpack(x,h,w):
    a=x.reshape(h//32,w//32,2,2,3,2,16,16)
    assert torch.equal(a[:,:,:,:,:,0],a[:,:,:,:,:,1])
    return a[:,:,:,:,:,0].permute(4,0,2,5,1,3,6).reshape(3,h,w)
def pack(a):
    c,h,w=a.shape
    return a.reshape(c,h//32,2,16,w//32,2,16).permute(1,4,2,5,0,3,6).unsqueeze(5).expand(-1,-1,-1,-1,-1,2,-1,-1).reshape(-1,1536)
def rebuild(pv,grid,boxes):
    assert len(grid)==len(boxes)>=2
    images=[];at=0
    for (t,h,w) in grid:
        assert t==1
        blk=pv[at:at+h*w];at+=h*w
        img=unpack(blk,h*16,w*16);assert torch.equal(blk,pack(img))
        images.append(img)
    assert at==len(pv)
    target=images[-1];_,H,W=target.shape
    l,t,r,b=boxes[-1]; device=target.device
    X=(torch.arange(W,device=device)+.5)*((r-l)/W)+l
    Y=(torch.arange(H,device=device)+.5)*((b-t)/H)+t
    dest=torch.zeros_like(target);best=torch.zeros((H,W),device=device)
    idx=torch.full_like(best,-1,dtype=torch.int32)
    for i,(src,(x,y,z,q)) in enumerate(zip(images[:-1],boxes[:-1])):
        density=src.shape[1]*src.shape[2]/((z-x)*(q-y))
        mask=((X>=x)&(X<z))[None,:]&((Y>=y)&(Y<q))[:,None]&(best<density)
        if not mask.any():continue
        gy,gx=torch.meshgrid(2*(Y-y)/(q-y)-1,2*(X-x)/(z-x)-1,indexing='ij')
        if list(boxes[i])==list(boxes[-1]) and src.shape==target.shape:s=src
        else:s=F.grid_sample(src[None].float(),torch.stack([gx,gy],-1)[None],mode='bicubic',padding_mode='border',align_corners=False)[0].clamp(-1,1)
        dest=torch.where(mask[None],s,dest);best[mask]=density;idx[mask]=i
    assert idx.min()>=0 and torch.isfinite(dest).all()
    density=H*W/((r-l)*(b-t))
    return pack(dest),dict(parts=[int((idx==i).sum()) for i in range(len(images)-1)],higher=float((best<density-1e-6).float().mean()),mae=float((target-dest).abs().mean()),identical=torch.equal(target,dest))
if __name__=='__main__':
    a=torch.rand(3,64,96)*2-1
    for old,target,box in [(a,a,[0,0,96,64]),(a,a[:,32:,32:64],[32,32,64,64])]:
        y,d=rebuild(torch.cat([pack(old),pack(target)]),[[1,4,6],[1,target.shape[1]//16,target.shape[2]//16]],[[0,0,96,64],box])
        assert torch.allclose(y,pack(target),atol=1e-5),d
    print('patch identity / shifted grid passed')
