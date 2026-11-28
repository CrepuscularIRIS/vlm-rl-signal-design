import pathlib,re,csv,sys,collections
p=pathlib.Path(sys.argv[1]); rows=list(csv.DictReader((p/'source_inventory.csv').open()))
# Patterns are intentionally ordered: specific variants precede generic base labels.
RULES=[
('R13-TREE','TreeOPO','sampling + token credit','tree_exec|temporal_structural'),
('R13-B4-CFULL','B4 CoordFull','coordinate token credit (typed dual box)','typed_geometry_full'),
('R13-B4-C24','B4 Coord24','coordinate token credit (24px)','coord24'),
('R13-B4-C9','B4 Coord short9','coordinate token credit short attempt','token_short9'),
('R13-B4-V5','B4 v5','turn marginal geometry advantage','b4_v5|b4_run.*v5'),
('R13-B4-V4','B4 v4','trajectory geometry advantage','b4_v4'),
('R13-B4-INIT','B4 initial / resume','geometry credit, exact attempt config separate','pruned.*b4'),
('R13-TCR','TCR/PBRS','temporal credit','pv2_tcr'),
('R13-GAMMA','Gamma95/PBRS','discounted return + temporal credit','gamma95'),
('R13-PBRS-D','PBRS delta','temporal potential + centered delta','pbrs_delta'),
('R13-PBRS-Q','PBRS QS','forced-answer potential credit','pbrs_qs'),
('R13-PBRS-STEP','Step-level PBRS','step-level credit / control','pbrs_step_level3'),
('R13-GF','Frozen vision std GRPO','outcome-only group advantage + freeze','fv2beh4kch.*pv2_vitfrozen'),
('R13-BF','Frozen vision base GRPO','base-init outcome-only group advantage + freeze','base_native.*vitfrozen'),
('R13-G','Cropheavy standard GRPO (original)','outcome-only group advantage','fv2beh4kch.*pv2'),
('R13-P','fv2prim GRPO','outcome-only group advantage','fv2prim.*pv2'),
('R13-BASE','Base/native GRPO','base-init outcome-only group advantage','base.*grpo8'),
('SFT-4K','fv2beh4kch SFT','behavior cold-start corpus','sft_fv2beh4kch'),
('SFT-5K','fv2beh5k SFT','behavior corpus 5K','sft_fv2beh5k'),
('SFT-PRIM','fv2prim SFT','formal primary corpus','sft_fv2prim'),
('SFT-FV1C5','fv1c5 SFT','formal cap5 corpus','sft_fv1c5'),
('SFT-FV1','fv1 SFT','formal v1 corpus','sft_fv1_'),
('SFT-B','BSFT causal SFT','causal narrative supervision','sft_bsft'),
('SFT-A','v2.2 answer-only SFT','answer-only supervision','sft_v22'),
('SFT-C1000','coord1000 SFT','coordinate-format dataset','coord1000'),
('L-DTPO','DTPO','turn loss weights','dtpo'),
('L-SAPO','SAPO','turn-level GAE','sapo'),
('L-HTAU','H-tau','DAPO + gated geometry reward','htau|d2_ht5'),
('L-SB','DAPO-SB','stop-relative advantage','sb_dapo|/sb_'),
('L-SG-V3','SG strat','within-outcome-layer centered process advantage','sgv3'),
('L-SG-V2','SG max / max2','psi-v2 shaping reward','sgv2'),
('L-SG','SG A / AB / ABC','process signal ablation (see historic reports)','/sg_[a-z]'),
('L-ENTRY','Update entry R/P','replay/oversampling admission','entry_'),
('L-G1','G1 R-read','reading consistency reward','d2_g1_rread'),
('L-BSFTC','BSFT causal + GRPO','changed SFT initialization','bsftc_grpo'),
('L-V53','v53 control/decision','RLOO/crop cost + optional first-action auxiliary loss','v53'),
('L-PO','PO SP/CA or DLOO','PO optimizer/credit comparison','po_[cs][ap]|dloo'),
('L-RLOO','RLOO','leave-one-out baseline/cost variant','rloo'),
('L-FLOOR','GRPO std floor','group standard-deviation floor / crop cost','floor_'),
('L-COST','GRPO crop cost','crop-cost reward variants','cropcost|_cc(?:_|[./])'),
('L-GIGPO','GiGPO','optimizer/credit baseline','gigpo'),
('L-GSPO','GSPO','sequence-level optimization baseline','gspo'),
('R-DAPO','Formal 4B DAPO','optimizer / dynamic sampling','formal_v1_grpo/.*dapo'),
('L-DAPO','DAPO','optimizer/dynamic sampling baseline','dapo'),
('R-TPT','4B throughput / smoke','execution throughput or smoke; not method training','fv1tput|formal_v1_tput'),
('L-GRPO','GRPO','historical outcome/group baseline or named ablation','grpo|v52'),
('L-EVID','Evidence credit pilot','historical credit pilot, variant-specific config unverified','credit_|/bev_|/d2_|/e2_'),
]
for r in rows:
 hit=next(((id,name,axis) for id,name,axis,pat in RULES if re.search(pat,r['source'],re.I)),('UNMAPPED','Not independently identified','source alias only'))
 r['design_id'],r['design_label'],r['changed_component']=hit
 q=pathlib.PurePosixPath(r['source']);r['variant_alias']=q.parent.name if q.name in ('train.log','rollouts.jsonl','updates.jsonl','updates_rank0.jsonl','updates_rank1.jsonl','trainer_log.jsonl','trainer_state.json') else q.stem
 r['status_boundary']={'R13-TREE':'step51 complete; nine-bench not located','R13-B4-CFULL':'step51 / full9 B5','R13-B4-V5':'step51 across attempts / full9 B5','R13-B4-V4':'step24 hard subset; not full51','R13-B4-C24':'stopped before first complete step','R13-B4-C9':'stopped after two complete steps (rollout may include next incomplete step)','R13-GF':'step51 / full9 B5','SFT-4K':'620 step SFT'}.get(hit[0],'see original source/receipt; logged steps alone are not proof of completion')
with (p/'design_index.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=['design_id','design_label','changed_component','variant_alias','status_boundary']+list(rows[0].keys())[:-5]);w.writeheader();w.writerows(rows)
print(collections.Counter(r['design_id'] for r in rows))
