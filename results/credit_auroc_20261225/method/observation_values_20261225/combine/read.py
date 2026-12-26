import pandas as pd

x = pd.read_csv("auc.csv")
print(
    x[x.panel.str.startswith(("actor", "sft"))]
    .pivot(index=["panel", "match", "n", "pos"], columns="score", values="auc")
    .round(3)
    .to_string()
)
print(
    x.query("panel in ['MC','pixels'] & match=='any'")
    .pivot(index=["panel", "target"], columns="score", values="auc")
    .round(3)
    .to_string()
)
print(
    x.query(
        "panel in ['actor_all','sft_all'] & score in ['guard','guardR','nextR','jointMin','optimist'] & match=='any'"
    )[["panel", "score", "auc", "lo", "hi", "d", "dl", "dh"]]
    .round(3)
    .to_string(index=False)
)
