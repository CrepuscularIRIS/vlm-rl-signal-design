"""Online C/B/T/M reset groups, sharing only a same-update first crop."""
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


def digest(*parts):
    return hashlib.sha256("/".join(map(str, parts)).encode()).digest()


def overlap(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))


def blur(parent, full_size, box, target_size):
    w, h = full_size
    rect = tuple(v * p / s for v,p,s in zip(box, (parent.width,parent.height)*2, (w,h)*2))
    return parent.resize(target_size, Image.Resampling.BICUBIC, box=rect)


def shifted(box,size,uid):
    def seed(dx,dy):
        return int(hashlib.sha256(f"cc-section6-ref-v1:{uid}:{dx}:{dy}".encode()).hexdigest()[:8],16) % 2**31
    x,y,X,Y=box
    w,h=X-x,Y-y
    dx,dy,room=max([(1,0,(size[0]-X)/w),(-1,0,x/w),(0,1,(size[1]-Y)/h),(0,-1,y/h)],
                   key=lambda v:(v[2],seed(v[0],v[1])))
    mx,my=round(min(1,room)*w)*dx,round(min(1,room)*h)*dy
    return [x+mx,y+my,X+mx,Y+my]


def natural_record(state,proc,gold):
    from present import AREA_MAX
    from reward_caption import compute_score
    first=None
    if len(state["images"])>1:
        env=state["env"]
        def rate(i):
            x,y,X,Y=env.boxes[i]
            grid=state["grid"][i]
            dims=(env.images[i].size,state["images"][i].size,(16*grid[2],16*grid[1]))
            return min(1., *(min(w/(X-x),h/(Y-y)) for w,h in dims))
        first=dict(box=list(env.boxes[1]),ids=state["segments"][0][0],size=list(env.full.size),
                   can_blur=env.W*env.H>AREA_MAX and rate(0)<rate(1))
    text=""
    if state["terminal"]=="answer":
        tokens=[t for segment,policy in state["segments"] if policy for t in segment]
        text=proc.tokenizer.decode(tokens,skip_special_tokens=True)
    return dict(first=first,y=int(compute_score([dict(response=text,ground_truth=gold)])[0]))


def select_start(uid, metas, anchor, step, counts):
    from caption_env import render_view
    a=metas[anchor]["r_root"]["first"]
    box=a["box"]
    area=(box[2]-box[0])*(box[3]-box[1])
    firsts=[(i,m["r_root"]["first"]) for i,m in enumerate(metas) if i!=anchor and m["r_root"]["first"]]
    partial=[(overlap(f["box"],box),i) for i,f in firsts if 0<overlap(f["box"],box)<area]
    disjoint=[i for i,f in firsts if overlap(f["box"],box)==0]
    options={"C":anchor}
    if partial:
        options["T"]=min(partial,key=lambda x:(-x[0],x[1]))[1]
    moved=shifted(box,a["size"],uid)
    if disjoint or moved!=box:
        options["M"]=min(disjoint,key=lambda i:(metas[i]["r_root"]["y"],i)) if disjoint else None
    if a["can_blur"]:
        options["B"]=anchor
    def choose():
        return min(options,key=lambda k:(counts[k],digest("arm",step,uid,k)))
    arm=choose()
    if arm=="B":
        rec=metas[anchor]["caption_recipe"]
        args=(rec["min_px"],rec["max_px"])
        if render_view(rec["path"],box,*args).tobytes()==render_view(rec["path"],[*box,-1],*args).tobytes():
            del options["B"]
            arm=choose()
    slot=options[arm]
    origin="shift" if slot is None else "natural"
    first=a if slot is None else metas[slot]["r_root"]["first"]
    return dict(arm=arm,origin=origin,box=moved if slot is None else first["box"],
                tokens=None if slot is None else first["ids"],anchor=anchor,slot=slot,anchor_box=box)


def inject(st,spec,proc,min_px,max_px):
    from verl.utils.dataset import process_image
    from easyr1_caption import proto,receipt_chunk,grid_list,validate_images
    env=st["env"]
    box=spec["box"]
    ids=spec["tokens"]
    if ids is None:
        action=dict(source="original_image",bbox_2d=[v/d for v,d in zip(box,(env.W,env.H)*2)])
        text='<think>\nStep 1 | locate\nI inspect a region of [original_image].\n</think>\n<grounding>'+json.dumps(action)+'</grounding><|im_end|>'
        ids=proc.tokenizer.encode(text,add_special_tokens=False)
    parsed=proto.parse_step(proc.tokenizer.decode(ids,skip_special_tokens=True).strip())
    receipt=env.step(parsed)
    assert receipt and list(env.boxes[1])==box and env.remaining==4
    chunk=receipt_chunk(proc,receipt,ids[-1])
    raw=receipt["image"]
    if spec["arm"]=="B":
        raw=blur(st["images"][0],env.full.size,box,raw.size)
        env.images[1]=raw
    view=process_image(raw,min_px,max_px)
    encoded=proc(images=[view],text=[chunk],add_special_tokens=False,return_tensors="pt")
    receipt_ids=encoded["input_ids"][0].tolist()
    grid=grid_list(encoded["image_grid_thw"])
    validate_images(receipt_ids,grid,proc)
    assert len(st["ids"])+len(ids)+len(receipt_ids)<st["cap"]
    st["ids"].extend(ids+receipt_ids)
    st["segments"] += [(ids,False),(receipt_ids,False)]
    st["images"].append(view)
    st["grid"].extend(grid)
    st["r_prefix"]=len(ids)+len(receipt_ids)


def collect(self, natural, buffers):
    from verl.protocol import DataProto
    step=int(self.global_step)
    mm=natural.non_tensor_batch["multi_modal_data"]
    groups=len(natural)//8
    candidates={}
    originals={}
    for gen, labels in buffers:
        for i,meta in enumerate(gen.non_tensor_batch["multi_modal_data"]):
            originals[meta["env"]["qid"]]=(gen,labels,i)
    by_qid={}
    for j in range(groups):
        pack=list(mm[8*j:8*j+8])
        uid=pack[0]["caption_qid"]
        assert uid not in by_qid and all(m["caption_qid"]==uid for m in pack)
        by_qid[uid]=pack
        wins=[i for i,m in enumerate(pack) if m["r_root"]["y"] and not m["caption_excluded"] and m["r_root"]["first"]]
        if wins:candidates[uid]=wins[0]
    expected=(Path(os.environ["SHADOW_PASS_ORDER"])/"pass1_uids.txt").read_text().splitlines()[(step-1)*256:step*256]
    assert set(expected)==set(by_qid)
    # Keep full standard optimizer minibatches on every rank, including pass1's tail.
    mini=self.config.worker.actor.global_batch_size
    quota=(min(groups//4,len(candidates))//mini)*mini
    selected=sorted(candidates,key=lambda uid:digest("direct-reset-v1","selection",uid))[:quota]
    counts=Counter()
    starts=[]
    prompts=[]
    labels=[]
    for uid in sorted(selected,key=lambda uid:digest("arm-order",step,uid)):
        spec=select_start(uid,by_qid[uid],candidates[uid],step,counts)
        counts[spec["arm"]]+=1
        starts.append(dict(uid=uid,**{k:v for k,v in spec.items() if k!="tokens"}))
        gen,lab,i=originals[uid]
        prompt=gen[i:i+1]
        meta=dict(prompt.non_tensor_batch["multi_modal_data"][0])
        meta["r_start"]=spec
        prompt.non_tensor_batch["multi_modal_data"]=prompt.non_tensor_batch["multi_modal_data"].copy()
        prompt.non_tensor_batch["multi_modal_data"][0]=meta
        prompts.append(prompt)
        label=lab[i:i+1]
        label.non_tensor_batch["uid"]=label.non_tensor_batch["uid"].copy()
        label.non_tensor_batch["uid"][0]=f"reset/{step}/{uid}/{spec['arm']}"
        labels.append(label)
    for m in mm:
        m["r_y"]=m.pop("r_root")["y"]
    parts=[natural]
    for j in range(0,quota,64):
        inp=DataProto.concat(prompts[j:j+64])
        output=self.actor_rollout_ref_wg.generate_sequences(inp)
        extra=DataProto.concat(labels[j:j+64]).repeat(repeat_times=8,interleave=True).union(output)
        assert len(extra)==len(inp)*8
        for i,m in enumerate(extra.non_tensor_batch["multi_modal_data"]):
            s=starts[j+i//8]
            assert m["caption_qid"]==s["uid"] and m["r_arm"]==s["arm"] and m["r_prefix"]>0
            assert not extra.batch["response_mask"][i,:m["r_prefix"]].any()
        parts.append(extra)
    d=Path(os.environ["SHADOW_EVIDENCE"])
    with (d/"starts.jsonl").open("a") as f:
        f.write(json.dumps(dict(step=step,natural=groups,eligible=len(candidates),quota=quota,counts=counts,starts=starts))+"\n")
    print(f"[direct-R] step={step} natural={groups} extra={quota} arms={dict(counts)}",flush=True)
    return DataProto.concat(parts) if quota else natural


def audit(data,mm,scores):
    import torch
    uids=data.non_tensor_batch["uid"]
    groups=defaultdict(list)
    for i,(uid,m,y) in enumerate(zip(uids,mm,scores,strict=True)):
        assert y in (0,1)
        if m.get("r_arm","N")=="N":assert y==m["r_y"]
        groups[uid].append(i)
    tally=defaultdict(Counter)
    for indices in groups.values():
        assert len(indices)==8
        arm=mm[indices[0]].get("r_arm","N")
        valid=[i for i in indices if not mm[i]["caption_excluded"]]
        mixed=len({scores[i] for i in valid})==2
        tally[arm]["groups"]+=1
        tally[arm]["mixed"]+=int(mixed)
        tally[arm]["correct"]+=sum(int(scores[i]) for i in indices)
        for i in indices:
            mask=data.batch["response_mask"][i].bool()
            if arm!="N":assert not mask[:mm[i]["r_prefix"]].any()
            vals=data.batch["advantages"][i][mask]
            if not mixed:assert torch.count_nonzero(vals)==0
            elif vals.numel():assert (vals>0).all() if scores[i] else (vals<0).all()
    with (Path(os.environ["SHADOW_EVIDENCE"])/"branch_updates.jsonl").open("a") as f:
        f.write(json.dumps(dict(tally=tally))+"\n")
