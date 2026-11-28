"""Build the report and preprint figures from the existing project files."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("repo", type=Path)
p.add_argument("destination", type=Path)
p.add_argument("illustration", type=Path)
p.add_argument("--sprite", type=Path, required=True)
args = p.parse_args()
ROOT, OUT = args.repo, args.destination
OUT.mkdir(parents=True, exist_ok=True)
INK, MUTED, LINE = "#18283C", "#4E6174", "#DCE4EB"
TEAL, COPPER, BLUE = "#087F82", "#AA5536", "#315D93"
COOL, WARM, PALE = "#E8F4F3", "#FBF0EA", "#F4F7FA"
plt.rcParams.update({
    "font.family":"DejaVu Sans", "font.size":9, "text.color":INK,
    "axes.labelcolor":INK, "axes.edgecolor":LINE, "xtick.color":MUTED,
    "ytick.color":MUTED, "axes.spines.top":False, "axes.spines.right":False,
    "pdf.fonttype":42, "savefig.facecolor":"white", "axes.facecolor":"white"
})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def canvas(height):
    fig, ax = plt.subplots(figsize=(7.15, height))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0, 7.15), ylim=(0, height))
    ax.axis("off")
    return fig, ax


def txt(ax, x, y, value, size=9.2, color=INK, weight="normal", ha="left"):
    ax.text(x, y, value, fontsize=size, color=color, fontweight=weight,
            ha=ha, va="center", linespacing=1.35)


def rule(ax, x0, x1, y):
    ax.plot([x0, x1], [y, y], color=LINE, lw=.9, zorder=0)


def box(ax, x, y, w, h, title, detail="", fill=PALE, accent=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.07",
                                edgecolor=LINE, facecolor=fill, linewidth=.8))
    txt(ax, x + w/2, y + h*(.67 if detail else .5), title, 9.8, accent, "bold", "center")
    if detail:
        txt(ax, x + w/2, y + h*.28, detail, 8.1, MUTED, ha="center")


def arrow(ax, x0, y0, x1, y1, color=MUTED):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                 mutation_scale=10, lw=1.05, color=color))


# Shared study overview. The generated illustration is decorative and labelled.
f, a = canvas(2.65)
for x, title, col in [(0.16, "Data", INK), (2.60, "Experiments", INK), (5.00, "Evaluation", INK)]:
    txt(a, x, 2.44, title, 12.4, col, "bold")
    rule(a, x, x+1.98, 2.24)
for x in (2.39, 4.79):
    a.plot([x,x],[.15,2.50], color=LINE, lw=.8)
if args.illustration.is_file():
    thumb=f.add_axes([.022,.416,.153,.31])
    thumb.imshow(mpimg.imread(args.illustration))
    thumb.axis("off")
    txt(a,1.25,1.53,"Schematic\nMRI",7.8,MUTED)
txt(a,.16,2.04,"PanSegData · T1 MRI",9.7,TEAL,"bold")
txt(a,.16,.94,"Development centres",9.2,INK,"bold")
txt(a,.16,.72,"250 train · 63 validation",8.8,MUTED)
txt(a,.16,.43,"External centres",9.2,INK,"bold")
txt(a,.16,.21,"72 cases · 3 centres",8.8,MUTED)
txt(a,2.60,2.04,"Baseline reproduction",9.5,INK,"bold")
txt(a,2.60,1.80,"PanSegNet and nnU-Net",8.6,MUTED)
txt(a,2.60,1.50,"Supervision and appearance",9.5,INK,"bold")
txt(a,2.60,1.19,"Anatomy priors, randomisation\nand intensity correction",8.5,MUTED)
txt(a,2.60,.69,"Label-conditioned synthesis",9.5,TEAL,"bold")
txt(a,2.60,.38,"Real-only, mixed and synthetic-only\nInternal feasibility experiment",8.5,MUTED)
txt(a,5.00,2.04,"Held-out evaluation",9.5,TEAL,"bold")
txt(a,5.00,1.80,"Baselines and ensemble",8.6,MUTED)
txt(a,5.00,1.50,"Transductive self-training",9.5,COPPER,"bold")
txt(a,5.00,1.26,"Unlabelled external images",8.6,MUTED)
txt(a,5.00,.96,"Supervised adaptation",9.5,COPPER,"bold")
txt(a,5.00,.72,"48 labelled external cases per fold",8.5,MUTED)
txt(a,5.00,.24,"Dice · HD95 · ASSD · precision · recall",7.9,MUTED)
save(f,"01-study-overview")

# Illustrated methods panels. All labels and diagram geometry are set in code.
from matplotlib.patches import Polygon, Rectangle
from matplotlib.colors import to_rgb

artwork = {}
if args.sprite:
    sheet = mpimg.imread(args.sprite)
    h, w = sheet.shape[:2]
    artwork = {
        "mri": sheet[:h//2,:w//2],
        "labels": sheet[:h//2,w//2:],
        "pancreas": sheet[h//2:,:w//2],
        "synthetic": sheet[h//2:,w//2:],
    }


def art(ax, key, x, y, w, h):
    if key in artwork:
        ax.imshow(artwork[key], extent=(x,x+w,y,y+h), aspect="auto", zorder=0)


def line(ax, pts, colour=MUTED, **kwargs):
    ax.plot(*zip(*pts), color=colour, lw=1, **kwargs)


def feature(ax,x,y,w,h,col=BLUE):
    rgb=np.array(to_rgb(col))
    def shade(v):
        return tuple(rgb*v+np.ones(3)*(1-v))
    d=.13
    for pts, fill in [
        ([(x,y),(x+w,y),(x+w,y+h),(x,y+h)],shade(.17)),
        ([(x,y+h),(x+d,y+h+d*.65),(x+w+d,y+h+d*.65),(x+w,y+h)],shade(.10)),
        ([(x+w,y),(x+w+d,y+d*.65),(x+w+d,y+h+d*.65),(x+w,y+h)],shade(.36)),
    ]:
        ax.add_patch(Polygon(pts,facecolor=fill,edgecolor=col,lw=.75,zorder=3))
    for k in (1,2):
        a=x+k*w/3
        ax.plot([a,a],[y,y+h],color=shade(.43),lw=.55,zorder=4)


def matrix(ax,x,y,cols,rows,cell,col,mode="diagonal"):
    rgb=np.array(to_rgb(col))
    for j in range(rows):
        for i in range(cols):
            if mode=="diagonal":
                alpha=.13+.62*np.exp(-abs(i-j)*.9)
            elif mode=="columns":
                alpha=(.16,.34,.67,.30,.47,.19)[i%6]
            else:
                alpha=(.22,.66,.35,.18,.50,.30)[(i*3+j*5)%6]
            face=tuple(rgb*alpha+(1-alpha))
            ax.add_patch(Rectangle((x+i*cell,y+(rows-j-1)*cell),cell*.91,cell*.91,
                                   facecolor=face,edgecolor="none",zorder=2))


def caption(ax,x,y,head,detail="",col=INK):
    txt(ax,x,y,head,9.15,col,"bold","center")
    if detail:
        txt(ax,x,y-.19,detail,7.8,MUTED,ha="center")


def anatomy_icon(ax,key,cx,cy,size):
    art(ax,key,cx-size/2,cy-size/2,size,size)


# Figure 2: a U-shaped spatial hierarchy with skip connections.
f,a=canvas(2.86)
txt(a,.16,2.67,"PanSegNet architecture",11.6,INK,"bold")
anatomy_icon(a,"mri",.53,1.64,.98)
anatomy_icon(a,"pancreas",6.61,1.64,.96)
caption(a,.55,1.02,"T1 volume")
caption(a,6.58,1.02,"Pancreas mask")
coords=[(1.19,1.66,.46,.58),(1.98,1.20,.36,.46),(2.66,.80,.29,.35),
        (3.95,.80,.29,.35),(4.61,1.20,.36,.46),(5.35,1.66,.46,.58)]
for x,y,w,h in coords:
    feature(a,x,y,w,h)
arrow(a,.96,1.92,1.17,1.92)
arrow(a,5.98,1.92,6.18,1.92)
for i,j in ((0,1),(1,2),(3,4),(4,5)):
    x,y,w,h=coords[i]; xx,yy,ww,hh=coords[j]
    arrow(a,x+w+.15,y+h*.43,xx-.025,yy+hh*.52)
for i,j,top in [(0,5,2.38),(1,4,1.88),(2,3,1.46)]:
    x,y,w,h=coords[i]; xx,yy,ww,hh=coords[j]
    start=x+w*.5+.03; end=xx+ww*.5+.03
    line(a,[(start,y+h+.085),(start,top),(end,top)],BLUE,ls=(0,(3,2)))
    arrow(a,end,top,end,yy+hh+.095,BLUE)
txt(a,3.54,2.52,"Skip connections",8.0,BLUE,ha="center")
box(a,3.10,.63,.71,.56,"",fill=COOL,accent=TEAL)
txt(a,3.455,.91,"Attention",8.1,TEAL,"bold","center")
line(a,[(3.04,.91),(3.10,.91)],TEAL)
arrow(a,3.82,.91,3.96,.91,TEAL)
caption(a,1.94,.53,"3D encoder","Coarser spatial grids")
caption(a,4.99,.53,"3D decoder","Restored spatial grids")
rule(a,.16,6.99,.23)
txt(a,.16,.10,"Plain nnU-Net follows the same U-shaped design without the attention block.",8.0,MUTED)
save(f,"02-model-architecture")

# Figure 3: make the matrix sizes and contraction order visible.
f,a=canvas(2.76)
txt(a,.16,2.56,"Linear attention at the bottleneck",11.6,INK,"bold")
for x,head,d,col in [
    (.16,"A   Standard attention","Relates every token to every other token.",INK),
    (3.73,"B   PanSegNet linear attention","Pools key–value context before applying queries.",TEAL),
]:
    txt(a,x,2.26,head,10.25,col,"bold")
    txt(a,x,2.05,d,8.35,MUTED)
    rule(a,x,x+3.13,1.91)
line(a,[(3.53,.30),(3.53,2.35)],LINE)
matrix(a,.27,.84,4,6,.129,BLUE,"columns")
matrix(a,1.17,.84,6,6,.129,COPPER)
matrix(a,2.47,.84,4,6,.129,BLUE,"columns")
arrow(a,.85,1.22,1.12,1.22)
arrow(a,2.02,1.22,2.40,1.22)
caption(a,.52,.65,"Q","N × d")
caption(a,1.54,.65,"Token map","N × N",COPPER)
caption(a,2.72,.65,"Output","N × d")
txt(a,1.56,1.75,"QKᵀ → softmax",8.4,COPPER,"bold","center")
txt(a,2.22,1.39,"× V",7.7,MUTED,ha="center")
matrix(a,3.99,.84,4,6,.129,BLUE,"columns")
matrix(a,4.84,.96,4,4,.129,TEAL,"mixed")
matrix(a,6.01,.84,4,6,.129,TEAL,"columns")
arrow(a,4.56,1.22,4.77,1.22)
arrow(a,5.42,1.22,5.94,1.22)
caption(a,4.24,.65,"K and V","N × d each")
caption(a,5.09,.65,"Context","d × d",TEAL)
caption(a,6.26,.65,"Output","N × d")
txt(a,5.08,1.75,"K̂ᵀV",8.4,TEAL,"bold","center")
txt(a,5.68,1.43,"Apply Q̂",7.45,MUTED,ha="center")
rule(a,.16,6.99,.30)
txt(a,.16,.14,"N = spatial tokens.  d = per-head feature width.  Q̂ and K̂ are normalised queries and keys.",7.8,MUTED)
save(f,"03-linear-attention")

# Figure 4: anatomical cues and explicit valid/invalid supervision.
f,a=canvas(2.80)
txt(a,.16,2.59,"Anatomy-prior supervision",11.6,INK,"bold")
txt(a,.16,2.36,"Expert pancreas labels and automatically segmented neighbouring organs",8.6,MUTED)
for x,key,head,detail in [(1.0,"pancreas","Expert pancreas","Always used"),
                          (2.78,"labels","Organ pseudo-labels","TotalSegmentator + QC")]:
    anatomy_icon(a,key,x,1.66,1.12)
    caption(a,x,1.02,head,detail)
line(a,[(1.02,.74),(1.02,.63),(3.68,.63),(3.68,1.43)])
line(a,[(2.79,.74),(2.79,.63)])
arrow(a,3.68,1.43,4.00,1.43,TEAL)
box(a,4.05,1.15,2.89,.63,"Partial-label loss","Retain pancreas + reliable organs",COOL,TEAL)
txt(a,4.08,2.11,"Reliable organ",8.7,TEAL,"bold")
txt(a,4.08,1.92,"Mean auxiliary Dice × 0.5",8.2,MUTED)
txt(a,4.08,.85,"Unreliable organ",8.7,COPPER,"bold")
txt(a,4.08,.56,"Omit from auxiliary Dice; marginalise with\nbackground in cross-entropy.",8.0,MUTED)
rule(a,.16,6.99,.32)
txt(a,.16,.15,"Anatomy drawings are schematic. Reliability is assessed per case and per organ.",7.9,MUTED)
save(f,"04-anatomy-priors")


def signal(ax,x,y,w,h,kind,col=TEAL):
    xx=np.linspace(0,1,70)
    if kind=="remap":
        yy=xx**1.55
    elif kind=="bias":
        yy=.21+.60*np.sin(np.pi*(.10+.75*xx))
    elif kind=="blur":
        yy=.1+.82*np.exp(-((xx-.5)/.23)**2)
    else:
        yy=.46+.24*np.sin(np.pi*2.15*xx)+.11*np.cos(np.pi*5.25*xx)
    line(ax,[(x,y+h),(x,y),(x+w,y)],LINE)
    ax.plot(x+xx*w,y+yy*h,color=col,lw=1.18)


# Figure 5: input/output artwork plus the distinct perturbation operators.
f,a=canvas(3.08)
for key,x,y in [("labels",.06,1.83),("synthetic",5.83,1.83),("mri",.06,.38),("synthetic",5.83,.38)]:
    art(a,key,x,y,1.23,.83)
txt(a,.16,2.91,"A   Label-conditioned synthesis",11.15,TEAL,"bold")
txt(a,.16,1.48,"B   Appearance randomisation",11.15,INK,"bold")
rule(a,.16,6.99,1.63)
for y,one,two in [(2.39,"Label map","Synthetic T1"),(.94,"Real T1","Augmented T1")]:
    arrow(a,1.22,y-.16,1.70,y-.16,TEAL)
    arrow(a,5.37,y-.16,5.86,y-.16,TEAL)
    caption(a,.71,y-.56,one)
    caption(a,6.39,y-.56,two)
box(a,1.77,1.93,3.53,.66,"Parametric tissue rendering","Sample intensities, then apply appearance effects",COOL,TEAL)
for i,(label,kind) in enumerate([("Remap","remap"),("Bias field","bias"),("Blur","blur"),("Mixing","mix")]):
    x=1.85+i*.86
    signal(a,x,.67,.60,.38,kind,BLUE)
    txt(a,x+.30,.48,label,8.15,MUTED,ha="center")
rule(a,.16,6.99,.24)
txt(a,.16,.10,"Schematic illustrations. Training transforms retain the corresponding segmentation labels.",7.8,MUTED)
save(f,"05-generative-training")


# Figure 6: probability aggregation, then a separate teacher/student pathway.
f,a=canvas(2.96)
txt(a,.16,2.77,"A   Six-model probability ensemble",11.35,TEAL,"bold")
for j in range(6):
    x=.22+(j%3)*.38; y=1.91+(j//3)*.28
    matrix(a,x,y,4,4,.058,BLUE,"mixed" if j%2 else "diagonal")
txt(a,.72,1.73,"Six model outputs",8.45,INK,"bold","center")
arrow(a,1.41,2.12,1.89,2.12)
matrix(a,2.06,1.93,4,4,.105,TEAL,"mixed")
txt(a,2.27,1.73,"Mean probability",8.45,INK,"bold","center")
arrow(a,2.61,2.12,3.51,2.12,TEAL)
txt(a,3.06,2.27,"p > 0.5",8.35,TEAL,"bold","center")
anatomy_icon(a,"pancreas",4.05,2.14,.88)
txt(a,4.05,1.73,"Pancreas mask",8.45,INK,"bold","center")
line(a,[(4.68,1.76),(4.68,2.50)],LINE)
txt(a,4.91,2.29,"Equal-weight averaging",8.9,TEAL,"bold")
txt(a,4.91,2.00,"Per voxel, across\nsource-trained models.",8.1,MUTED)
rule(a,.16,6.99,1.55)
txt(a,.16,1.36,"B   Transductive self-training",11.35,COPPER,"bold")
anatomy_icon(a,"mri",.65,.79,.87)
arrow(a,1.14,.81,1.59,.81,COPPER)
box(a,1.63,.56,1.27,.51,"Ensemble",fill=WARM,accent=COPPER)
arrow(a,2.94,.81,3.34,.81,COPPER)
anatomy_icon(a,"pancreas",3.81,.80,.83)
arrow(a,4.27,.81,4.65,.81,COPPER)
box(a,4.70,.54,2.21,.58,"Student model","Also trains on labelled source scans",WARM,COPPER)
txt(a,.69,.30,"Unlabelled external T1",7.3,INK,"bold","center")
txt(a,3.81,.34,"External pseudo-labels",8.1,INK,"bold","center")
txt(a,.16,.10,"Illustrations are schematic. The student sees the external images during training.",7.8,MUTED)
save(f,"06-ensemble-self-training")

def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


results = "results/ensemble_arm_c/"
val = load(results+"v3_val_percase.json")
ext = load(results+"v3_ext_percase.json")
few = load(results+"fewshot_percase.json")
val["fewshot"], ext["fewshot"] = few["val"], few["ext"]


def gains(d, models):
    ids = sorted(d["panseg"])
    return [100*np.mean([d[m][i]["dice"] - d["panseg"][i]["dice"] for i in ids]) for m in models]


def axis_grid(ax, direction="y"):
    ax.grid(axis=direction, color=LINE, linewidth=.7)
    ax.set_axisbelow(True)


rows = [("base_s2","Seed repeat"),("nnunet600","nnU-Net · 600 epochs"),("nnunet1000","nnU-Net · 1,000 epochs"),
        ("anatB","Anatomy priors"),("domrand","Appearance randomisation"),("E6_all","Six-model ensemble"),
        ("selftrain","Self-training*"),("fewshot","Supervised adaptation†")]
models, labels = zip(*rows)
f,a = plt.subplots(figsize=(7.15,3.04))
f.subplots_adjust(left=.34,right=.97,top=.83,bottom=.19)
y=np.arange(len(rows))
v,e=gains(val,models),gains(ext,models)
a.plot([v,e],[y,y],color="#ABBACA",lw=1.05)
a.scatter(v,y,color=BLUE,s=34,label="Internal validation (63)",zorder=3)
a.scatter(e,y,facecolors="white",edgecolors=TEAL,linewidths=1.5,s=34,marker="D",label="External centres (72)",zorder=4)
a.set(yticks=y,yticklabels=labels,xlim=(-.09,1.0),xticks=np.arange(0,1.01,.2),xlabel="Mean Dice change from baseline (points)")
a.invert_yaxis()
a.axvline(0,color=MUTED,lw=.8)
a.spines["left"].set_visible(False)
a.tick_params(axis="y",length=0)
axis_grid(a,"x")
a.legend(loc="lower left",bbox_to_anchor=(-.008,1.04),ncol=2,frameon=False,borderaxespad=0,fontsize=8.3)
save(f,"07-method-comparison")

sub = load(results+"subset_summary.json")
external=load(results+"v3_ext_summary.json")
series = [("val",BLUE,"o","Internal"),("ext",TEAL,"D","External")]
centres=["NWU","AHN","MCA"]
comparison=[("panseg","PanSegNet",MUTED,"o"),("E6_all","Ensemble",TEAL,"D"),("selftrain","Self-training*",COPPER,"^")]


def curve(a, title=None):
    for split,col,marker,lab in series:
        vals=[100*sub[f"{split}|no_selftrain|size{i}"]["trimmed_gain"] for i in range(1,7)]
        a.plot(range(1,7),vals,color=col,marker=marker,ms=4.4,lw=1.55,label=lab)
    a.set(xlabel="Models in ensemble",ylabel="Trimmed Dice gain (points)",xticks=range(1,7),ylim=(0,.50))
    if title: a.set_title(title,loc="left",fontweight="bold",fontsize=10)
    a.legend(loc="lower right",frameon=False,fontsize=8)
    axis_grid(a)


f,a=plt.subplots(figsize=(3.55,2.36))
f.subplots_adjust(left=.25,right=.96,top=.96,bottom=.22)
curve(a)
save(f,"08a-ensemble-size")

f,(a,b)=plt.subplots(1,2,figsize=(7.15,2.72))
f.subplots_adjust(left=.115,right=.985,top=.84,bottom=.23,wspace=.38)
curve(a,"A   Ensemble size")
for j,(key,lab,c,m) in enumerate(comparison):
    b.scatter(np.arange(3)+(j-1)*.15,[external[key][i]["dice"]["mean"] for i in centres],
              color=c,marker=m,s=34,label=lab,zorder=3)
b.set(xlim=(-.44,2.44),ylim=(.74,.827),ylabel="Mean Dice",xticks=range(3),xticklabels=centres)
b.set_title("B   Results by external centre",loc="left",fontweight="bold",fontsize=10)
b.legend(loc="upper right",frameon=False,fontsize=7.0,handletextpad=.25,labelspacing=.3)
axis_grid(b)
save(f,"08-ensemble-and-centres")

# Assemble the qualitative figure from the same saved image panes and Dice
# metadata as the existing report. Existing contour colours remain intact.
meta=load("docs/figures/overlays_meta.json")
ref=mpimg.imread(ROOT/"docs/figures/MCF_0034.png")[...,:3]
dark=ref.sum(2)<600/255
valid=dark[int(.30*len(ref)):int(.95*len(ref))].mean(0)>.55
edges=np.flatnonzero(np.diff(np.r_[False,valid,False].astype(int)))
spans=[(a,b) for a,b in zip(edges[::2],edges[1::2]) if b-a>150]
assert len(spans)==4
x0,x1=spans[0]
rr=np.where(dark[:,x0:x1].mean(1)>.55)[0]
y0,y1=rr.min(),rr.max()+1
f,a=canvas(4.30)
left,cell,gap=1.20,1.18,.04
for k,t in enumerate(["T1 MRI","Expert label","PanSegNet","Ensemble"]):
    txt(a,left+k*(cell+gap)+cell/2,4.12,t,9.1,INK,"bold","center")
txt(a,6.56,4.12,"3D Dice",9.1,INK,"bold","center")
for row,(case,title,tag,colour) in enumerate([
    ("MCF_0034","Internal","Gain",TEAL),("NWU_0004","External","Gain",TEAL),("NYU_0095","Internal","Loss",COPPER)]):
    im=mpimg.imread(ROOT/f"docs/figures/{case}.png")
    assert im.shape[:2]==ref.shape[:2]
    bottom=2.78-row*1.22
    txt(a,.15,bottom+.70,title,9.2,INK,"bold")
    txt(a,.15,bottom+.44,tag,8.5,colour,"bold")
    for k,(l,r) in enumerate(spans):
        pane=f.add_axes([(left+k*(cell+gap))/7.15,bottom/4.3,cell/7.15,cell/4.3],zorder=3)
        pane.imshow(im[y0:y1,l:r],aspect="auto",interpolation="nearest")
        pane.axis("off")
    d=meta[case]["dice3d"]
    txt(a,6.56,bottom+.73,f"{d['baseline']:.3f}",9,MUTED,ha="center")
    txt(a,6.56,bottom+.46,f"→ {d['ensemble']:.3f}",9.3,colour,"bold","center")
f.legend([Line2D([],[],color="#00b7eb",lw=2),Line2D([],[],color="#ff7f00",lw=2)],
         ["Ground truth","Prediction"],loc="lower center",ncol=2,frameon=False,fontsize=8)
save(f,"09-qualitative-overlays")

f,a=plt.subplots(figsize=(3.55,2.52))
f.subplots_adjust(left=.35,right=.96,top=.88,bottom=.23)
arms=[("real","Real-only",TEAL),("mixed","Mixed",BLUE),("synth_v21","Synthetic v2.1",COPPER),("synth_v1","Synthetic v1",COPPER)]
values=[]
for i,(key,label,color) in enumerate(arms):
    cases=load(f"results/f3_runs/{key}_per_case_validation.json")
    x=float(np.mean([scores[0] for scores in cases.values()]))
    values.append(x)
    a.barh(i,x,color=color,height=.53)
    a.text(x+.025,i,f"{x:.3f}",va="center",fontsize=8.5)
a.set(yticks=range(4),yticklabels=[item[1] for item in arms],xlim=(0,1.01),
      xticks=np.linspace(0,1,6),xlabel="Mean Dice on real internal scans")
a.set_title("100 epochs · 63 validation cases",loc="left",fontsize=9,fontweight="bold")
a.invert_yaxis()
a.spines["left"].set_visible(False)
a.tick_params(axis="y",length=0)
axis_grid(a,"x")
save(f,"10-synthetic-feasibility")

# Single-column versions use the same styling and content at manuscript size.
f,a=plt.subplots(figsize=(3.375,3.42))
f.subplots_adjust(left=0,right=1,top=1,bottom=0)
a.set(xlim=(0,3.375),ylim=(0,3.42))
a.axis("off")
for y,title in [(3.26,"Data"),(2.28,"Experiments"),(1.22,"Evaluation")]:
    txt(a,.12,y,title,9.8,INK,"bold")
    rule(a,.12,3.255,y-.13)
txt(a,.12,2.99,"PanSegData · T1 MRI",8.1,TEAL,"bold")
txt(a,.12,2.75,"Development centres · 250 train / 63 validation",7.5,MUTED)
txt(a,.12,2.54,"External centres · 72 cases / 3 centres",7.5,MUTED)
thumb=f.add_axes([.744,.743,.216,.15])
thumb.imshow(mpimg.imread(args.illustration))
thumb.axis("off")
txt(a,.12,2.01,"Baseline reproduction",7.8,INK,"bold")
txt(a,1.64,2.01,"PanSegNet and nnU-Net",7.55,MUTED)
txt(a,.12,1.77,"Training variants",7.8,INK,"bold")
txt(a,1.64,1.77,"Priors and randomisation",7.25,MUTED)
txt(a,.12,1.52,"Label-conditioned synthesis",7.8,TEAL,"bold")
txt(a,1.92,1.52,"Internal feasibility only",7.25,MUTED)
txt(a,.12,.94,"Held-out evaluation",7.8,TEAL,"bold")
txt(a,1.53,.94,"Baselines and ensemble",7.55,MUTED)
txt(a,.12,.70,"Transductive self-training",7.8,COPPER,"bold")
txt(a,1.77,.70,"Unlabelled external images",7.4,MUTED)
txt(a,.12,.46,"Supervised adaptation",7.8,COPPER,"bold")
txt(a,1.67,.46,"48 labelled cases per fold",7.3,MUTED)
txt(a,.12,.15,"Dice · HD95 · ASSD · precision · recall",7.5,MUTED)
save(f,"01a-study-overview-column")

f,a=plt.subplots(figsize=(3.375,1.60))
f.subplots_adjust(left=.176,right=.98,top=.94,bottom=.26)
curve(a)
a.xaxis.label.set_size(8)
a.yaxis.label.set_text("Trimmed Dice gain\n(points)")
a.yaxis.label.set_size(7.3)
a.tick_params(labelsize=7.2,pad=2)
save(f,"08b-ensemble-size-column")

fw,fh=3.375,2.60
f,a=plt.subplots(figsize=(fw,fh))
f.subplots_adjust(left=0,right=1,top=1,bottom=0)
a.set(xlim=(0,fw),ylim=(0,fh))
a.axis("off")
left,cell,gap=.46,.58,.027
for j,title in enumerate(("T1 MRI","Expert","Baseline","Ensemble")):
    txt(a,left+j*(cell+gap)+cell/2,2.49,title,6.8,INK,"bold","center")
txt(a,3.15,2.49,"3D Dice",6.8,INK,"bold","center")
for row,(case,label,outcome,col) in enumerate([
        ("MCF_0034","Internal","Gain",TEAL),("NWU_0004","External","Gain",TEAL),
        ("NYU_0095","Internal","Loss",COPPER)]):
    im=mpimg.imread(ROOT/f"docs/figures/{case}.png")
    bottom=1.73-row*.735
    txt(a,.015,bottom+.39,label,6.6,INK,"bold")
    txt(a,.015,bottom+.23,outcome,6.6,col,"bold")
    for j,(l,r) in enumerate(spans):
        pane=f.add_axes(((left+j*(cell+gap))/fw,bottom/fh,cell/fw,.63/fh))
        pane.imshow(im[y0:y1,l:r],aspect="auto",interpolation="nearest")
        pane.axis("off")
    scores=meta[case]["dice3d"]
    txt(a,3.15,bottom+.40,f"{scores['baseline']:.3f}",6.8,MUTED,ha="center")
    txt(a,3.15,bottom+.23,f"→ {scores['ensemble']:.3f}",6.8,col,"bold","center")
f.legend([Line2D([],[],color="#00b7eb",lw=1.6),Line2D([],[],color="#ff7f00",lw=1.6)],
         ["Ground truth","Prediction"],loc="lower center",ncol=2,frameon=False,fontsize=6.8,
         bbox_to_anchor=(.5,.006),borderaxespad=0)
save(f,"09a-qualitative-overlays-column")
