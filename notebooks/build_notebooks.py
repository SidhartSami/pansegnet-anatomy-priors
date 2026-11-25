"""Builds and executes the two notebooks of this repository (run from the repository root: python notebooks/build_notebooks.py).
Both run on CPU in seconds and only need numpy, scipy, matplotlib and nbformat/nbconvert."""
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor


def nb(cells):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell(c) if k == 'md' else nbf.v4.new_code_cell(c) for k, c in cells]
    n.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
    return n


results = nb([
    ('md', "# Results walkthrough: baseline, modifications and ensemble\n\n"
           "This notebook recomputes the headline numbers of the report from the per-case result files in `results/ensemble_arm_c/` "
           "(no GPU, no data download needed). It reproduces the paired statistics: the 10%-trimmed mean of per-case Dice differences with a percentile bootstrap interval and a sign-flip test.\n\n"
           "Models: `panseg` (reproduced PanSegNet baseline), `base_s2` (seed repeat), `nnunet600`, `nnunet1000`, `anatB` (anatomy priors), `domrand` (appearance randomisation), "
           "`selftrain` (self-trained, transductive), and the ensembles `E6_all` (six models) and `E7_all` (plus the self-trained model)."),
    ('code', "import json, numpy as np\nimport matplotlib.pyplot as plt\nR = '../results/ensemble_arm_c/'\nval = json.load(open(R + 'v3_val_percase.json'))\next = json.load(open(R + 'v3_ext_percase.json'))\n"
             "print('models:', sorted(val))\nprint('internal cases:', len(val['panseg']), ' external cases:', len(ext['panseg']))"),
    ('md', "## Mean Dice per model"),
    ('code', "def mean_dice(d, m): return float(np.mean([v['dice'] for v in d[m].values()]))\n"
             "rows = [('panseg', 'Baseline PanSegNet'), ('base_s2', 'Seed repeat'), ('nnunet600', 'nnU-Net 600'), ('nnunet1000', 'nnU-Net 1000'), ('anatB', 'Anatomy priors'),\n"
             "        ('domrand', 'Appearance randomisation'), ('selftrain', 'Self-trained (transductive)'), ('E6_all', 'Six-model ensemble')]\n"
             "print(f\"{'model':30s} internal  external\")\nfor k, lab in rows:\n    print(f'{lab:30s} {mean_dice(val, k):.4f}    {mean_dice(ext, k):.4f}')"),
    ('md', "## Paired statistics against the baseline\n\n"
           "For each case the Dice difference (model minus baseline) is computed. The trimmed mean drops the most extreme 10% at each end, which makes the summary robust to a few unusual cases. "
           "The interval is a percentile bootstrap over cases; the p-value comes from randomly flipping the signs of the differences (sign-flip test)."),
    ('code', "def trimmed(v, p=0.1):\n    v = np.sort(v); k = int(len(v) * p); return v[k:len(v) - k].mean()\n\n"
             "def paired(d, model, ref='panseg', n=10000, seed=0):\n    cases = sorted(d[ref])\n    diff = np.array([d[model][c]['dice'] - d[ref][c]['dice'] for c in cases])\n"
             "    rng = np.random.default_rng(seed)\n    boot = [trimmed(rng.choice(diff, len(diff))) for _ in range(n)]\n"
             "    obs = trimmed(diff)\n    flips = np.array([trimmed(diff * rng.choice([-1, 1], len(diff))) for _ in range(n)])\n"
             "    p = (np.sum(np.abs(flips) >= abs(obs)) + 1) / (n + 1)\n    return obs, np.percentile(boot, [2.5, 97.5]), p\n\n"
             "for name, d in (('internal (63 cases)', val), ('external (72 cases)', ext)):\n    print(name)\n"
             "    for k, lab in rows[1:]:\n        obs, ci, p = paired(d, k)\n        print(f'  {lab:30s} trimmed gain {obs:+.4f}  [{ci[0]:+.4f}, {ci[1]:+.4f}]  p={p:.3f}')"),
    ('md', "The six-model ensemble is the only entry whose interval excludes zero on both cohorts. The seed repeat shows the noise floor: two identical baselines differ by about 0.14 Dice points in the mean."),
    ('md', "## Ensemble size curve\n\nGain over the single baseline for every subset of the existing models, averaged by subset size (from `subset_summary.json`, computed by `scripts/experiments/subset_curve.py`)."),
    ('code', "S = json.load(open(R + 'subset_summary.json'))\nfig, ax = plt.subplots(figsize=(4.5, 3))\nfor g, lab in (('val', 'internal'), ('ext', 'external')):\n"
             "    ax.plot(range(1, 7), [100 * S[f'{g}|no_selftrain|size{n}']['trimmed_gain'] for n in range(1, 7)], marker='o', label=lab)\n"
             "ax.set_xlabel('models in the ensemble'); ax.set_ylabel('Dice gain (points)'); ax.legend(); plt.tight_layout(); plt.show()"),
    ('md', "## Per-case view: where does the ensemble help?"),
    ('code', "cases = sorted(ext['panseg'])\nbase = np.array([ext['panseg'][c]['dice'] for c in cases]); ens = np.array([ext['E6_all'][c]['dice'] for c in cases])\n"
             "fig, ax = plt.subplots(figsize=(4, 4)); ax.scatter(base, ens, s=14); ax.plot([0, 1], [0, 1], 'k--', lw=0.8)\n"
             "ax.set_xlabel('baseline Dice'); ax.set_ylabel('ensemble Dice'); ax.set_title('External cases'); plt.tight_layout(); plt.show()\n"
             "d = ens - base\nprint('improved by >0.02:', int((d > 0.02).sum()), ' worsened by >0.02:', int((d < -0.02).sum()), ' median change:', round(float(np.median(d)), 4))"),
])

attention = nb([
    ('md', "# Standard versus linear attention (why the PanSegNet block is cheap)\n\n"
           "PanSegNet adds one attention block at the deepest level of the U-Net. There the volume is reduced to about 4 x 7 x 7 positions, i.e. N = 196 tokens. "
           "This notebook shows, with plain NumPy, what the block computes and why its cost grows linearly with N when the order of the matrix products is changed. "
           "The linear form below follows the normalisation used in the upstream code (softmax of the queries over the feature dimension and of the keys over the token dimension)."),
    ('code', "import numpy as np, time\nimport matplotlib.pyplot as plt\nrng = np.random.default_rng(0)\n\n"
             "def softmax(x, axis):\n    e = np.exp(x - x.max(axis=axis, keepdims=True)); return e / e.sum(axis=axis, keepdims=True)\n\n"
             "def standard_attention(Q, K, V):\n    A = softmax(Q @ K.T / np.sqrt(Q.shape[1]), axis=1)   # N x N attention map\n    return A @ V, A\n\n"
             "def linear_attention(Q, K, V):\n    q = softmax(Q, axis=1) / np.sqrt(Q.shape[1])       # softmax over features\n    k = softmax(K, axis=0)                           # softmax over tokens\n"
             "    context = k.T @ V                                # d x d summary, no N x N map\n    return q @ context\n\n"
             "N, d = 196, 32\nQ, K, V = (rng.normal(size=(N, d)) for _ in range(3))\nout_s, A = standard_attention(Q, K, V); out_l = linear_attention(Q, K, V)\n"
             "print('standard: attention map', A.shape, ' output', out_s.shape)\nprint('linear  : intermediate (d x d)', (d, d), ' output', out_l.shape)"),
    ('md', "## Cost as the number of tokens grows\n\nThe standard form builds an N x N map; the linear form only builds a d x d summary. We time both and count the multiply-adds."),
    ('code', "Ns = [100, 200, 400, 800, 1600, 3200]\nts, tl = [], []\nfor n in Ns:\n    Q, K, V = (rng.normal(size=(n, d)) for _ in range(3))\n"
             "    t = time.perf_counter(); [standard_attention(Q, K, V) for _ in range(5)]; ts.append((time.perf_counter() - t) / 5)\n"
             "    t = time.perf_counter(); [linear_attention(Q, K, V) for _ in range(5)]; tl.append((time.perf_counter() - t) / 5)\n"
             "flops_s = [2 * n * n * d * 2 for n in Ns]; flops_l = [2 * n * d * d * 2 for n in Ns]\n"
             "fig, ax = plt.subplots(1, 2, figsize=(8, 3))\nax[0].plot(Ns, ts, marker='o', label='standard'); ax[0].plot(Ns, tl, marker='o', label='linear'); ax[0].set_xlabel('tokens N'); ax[0].set_ylabel('seconds'); ax[0].legend()\n"
             "ax[1].plot(Ns, flops_s, marker='o', label='standard'); ax[1].plot(Ns, flops_l, marker='o', label='linear'); ax[1].set_yscale('log'); ax[1].set_xlabel('tokens N'); ax[1].set_ylabel('multiply-adds (approx.)'); ax[1].legend()\n"
             "plt.tight_layout(); plt.show()\nprint('at N = 196 the standard form needs about', 2 * 196 * 196 * d * 2 // 1000, 'k multiply-adds: already tiny')"),
    ('md', "## Reading\n\nAt the sizes used here (N about 200) both forms are cheap, so the efficiency argument is weak in this network; the practical question is whether global context at this one location helps segmentation. "
           "In our reproduction a plain nnU-Net without this block matched PanSegNet (see the report), so the evidence for a benefit is thin."),
])

for name, n in (('01_results_walkthrough', results), ('02_attention_demo', attention)):
    ExecutePreprocessor(timeout=300, kernel_name='python3').preprocess(n, {'metadata': {'path': 'notebooks'}})
    nbf.write(n, f'notebooks/{name}.ipynb')
    print('wrote', name)
