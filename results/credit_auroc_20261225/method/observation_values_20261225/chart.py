import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from build import D, csv


def font(sz, bold=False):
    return FontProperties(
        fname="/usr/share/fonts/opentype/noto/NotoSansCJK-"
        + ("Bold" if bold else "Regular")
        + ".ttc",
        size=sz,
    )


fig, ax = plt.subplots(figsize=(10.7, 5.9))
fig.subplots_adjust(left=0.27, right=0.81, top=0.81, bottom=0.18)
navy = "#162F47"
teal = "#087F77"
slate = "#607289"


def label(x, y, s, sz=12, b=False, color=navy):
    fig.text(x, y, s, fontproperties=font(sz, b), color=color)


label(0.036, 0.925, "观察之后，模型能否持续答对？这次改善能否归给这一刀？", 17, True)
label(
    0.036,
    0.86,
    "B16 选择题  /  点为 AUROC，横线为按原图族重抽的 95% 区间。每两行用同一批位置、同一标签。",
    11,
)
z = csv(D / "paired_auc.csv")
a = csv(D / "auc.csv")
groups = [
    (
        z,
        "panel=='all' & target=='stable3'",
        "连续两步均 ≥ 3/4  ·  295 刀",
        ["post", "shortmin"],
        ["本刀后 Gold", "两步较低 Gold"],
    ),
    (
        a,
        "panel=='MC' & target=='keep'",
        "全程高于刀前  ·  541 刀",
        ["A", "R"],
        ["本刀正涨幅", "全程保留增量"],
    ),
    (
        a,
        "panel=='MC_gain' & target=='keep'",
        "已改善后仍高于刀前  ·  184 刀",
        ["A", "R"],
        ["本刀正涨幅", "全程保留增量"],
    ),
]
ax.set_xlim(0.35, 0.95)
ax.set_ylim(-0.6, 8.5)
ax.axvline(0.5, ls="--", lw=1, color="#8496A6")
for j, (x, q, title, ss, labels) in enumerate(groups):
    y = 8 - 3 * j
    ax.text(
        0.02,
        y,
        title,
        transform=ax.get_yaxis_transform(),
        ha="left",
        va="center",
        color=navy,
        fontproperties=font(11, True),
        bbox=dict(fc="white", ec="none", pad=1),
    )
    for i, (s, l) in enumerate(zip(ss, labels)):
        r = x.query(q + ' & match=="any" & score==@s').iloc[0]
        yy = y - i * 0.8 - 0.8
        col = teal if i else slate
        ax.plot([r.lo, r.hi], [yy, yy], lw=2.3, c=col)
        ax.plot(r.auc, yy, "o", ms=8, c=col)
        ax.text(
            -0.028,
            yy,
            l,
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            color=col,
            fontproperties=font(11, i == 1),
        )
        ax.text(
            1.02,
            yy,
            f"{r.auc:.3f}  [{r.lo:.3f}, {r.hi:.3f}]",
            transform=ax.get_yaxis_transform(),
            va="center",
            color=col,
            fontsize=10,
        )
ax.set_yticks([])
ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
ax.tick_params(length=0, colors=slate)
ax.spines[:].set_visible(False)
ax.set_axisbelow(True)
ax.grid(axis="x", color="#E7EDF1")
label(
    0.036,
    0.046,
    "两步较低 Gold 和全程保留增量都使用了后续观察。三组配对差的区间均包含 0。",
    10,
)
fig.savefig(D / "retention.png", dpi=175)
