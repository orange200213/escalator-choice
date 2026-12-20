"""論文の白黒図を PNG、PDF、SVG で保存する。"""

import os
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib import patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from escalator_choice_model import EscalatorSimulation, Lane, ModelParams

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
out = ROOT / "output" / "figures"


def japanese_font():
    """環境変数 JP_FONT の指定を優先する。フォントは同梱しない。"""
    custom = os.getenv("JP_FONT")
    if custom:
        font = Path(custom).expanduser()
        fm.fontManager.addfont(str(font))
        return fm.FontProperties(fname=str(font)).get_name()
    for path in Path("/usr/share/fonts").glob("YuGoth[MB].ttc"):
        fm.fontManager.addfont(str(path))
    names = {f.name for f in fm.fontManager.ttflist}
    for name in ["Yu Gothic", "YuGothic", "Noto Sans CJK JP", "Noto Sans JP",
                 "Hiragino Sans", "Meiryo", "IPAexGothic", "IPAGothic"]:
        if name in names:
            return name
    raise SystemExit("日本語のフォントがありません。README.md の JP_FONT を確認してください。")


ink, B, O, G, gray, grid = ('#101010', '#101010', '#434343', '#5b5b5b', '#474747', '#d9d9d9')
light, boxD, boxC = ('#f7f7f7', '#ffffff', '#ededed')


def scale(index):
    colors = ['#fdfdfd', '#c8c8c8', '#888888', '#454545', '#171717']
    return LinearSegmentedColormap.from_list('paper', colors if index else colors[::-1])

mpl.rcParams.update({
    'font.family': [japanese_font(), 'DejaVu Sans'],
    'font.size': 9,
    'text.color': ink,
    'axes.edgecolor': ink,
    'axes.labelcolor': ink,
    'xtick.color': ink,
    'ytick.color': ink,
    'axes.spines.right': False,
    'axes.spines.top': False,
    'axes.grid': True,
    'grid.color': grid,
    'grid.linewidth': 0.55,
    'axes.axisbelow': True,
    'xtick.major.size': 2.5,
    'ytick.major.size': 2.5,
    'xtick.major.pad': 3,
    'ytick.major.pad': 3,
    'legend.frameon': False,
    'legend.handlelength': 2,
    'legend.handletextpad': 0.45,
    'legend.columnspacing': 1.25,
    'lines.linewidth': 1.5,
    'axes.labelpad': 4,
    'mathtext.fontset': 'dejavusans',
    'axes.unicode_minus': False,
    'hatch.linewidth': 0.48,
    'font.weight': 'medium',
    'axes.labelweight': 'medium',
    'xtick.labelsize': 8.8,
    'ytick.labelsize': 8.8,
    'legend.fontsize': 8.7,
    'axes.linewidth': 0.88,
    'svg.fonttype': 'path',
    'pdf.fonttype': 42,
    'path.simplify': False
})


def page(h):
    global fig
    fig = plt.figure(figsize=(7.5, h))


def title(x, y, s):
    fig.text(x, y, s, ha='center', va='center', fontsize=10.7, weight='bold')


def export(i):
    for fmt in ('svg', 'pdf', 'png'):
        fig.savefig(out / f'fig{i}.{fmt}', dpi=600)
    plt.close(fig)
    print(f'図{i} を保存しました。')


def parts(y=0.19, h=0.66):
    return [fig.add_axes([l, y, 0.422, h]) for l in [0.065, 0.561]]


def legend(ax, **kw):
    return ax.legend(borderaxespad=0.28, **kw)


def handle(c, s='-'):
    return Line2D([], [], color=c, ls=s, marker='o' if s == '-' else 's', ms=4, markerfacecolor=c if s == '-' else 'white')

beta = '$\\beta_S$'
habit = '$\\bar{\\beta}_H$'


def read(n):
    return pd.read_csv(DATA / f'exp{n}_summary.csv').set_index('group')


def figure1():
    """開始20秒後の状態と時系列を示す。図の例ではシード101を使う。"""
    page(5.22)
    hist = []
    for bs, bh in [(1.5, 1), (0, 0)]:
        m = EscalatorSimulation(ModelParams(beta_s=bs, beta_h_mean=bh), 101, True)
        for _ in range(201):
            m.step()
        if bs:
            riders = {k: v[:] for k, v in m.riders.items()}
            snap = m.history[-1]
        m.run()
        hist.append(m.history)
    assert (snap.n_wait_conv, snap.n_wait_dev, snap.n_esc_conv, snap.n_esc_dev) == (38, 0, 10, 1)
    a = fig.add_axes([0, 0.526, 1, 0.474], xlim=(0, 3000), ylim=(1000, 0))
    a.axis('off')

    def txt(x, y, s, n=10, c=ink, w='normal', ha='center'):
        a.text(x, y, s, ha=ha, va='center', color=c, fontsize=n, weight=w)

    def arr(x, y, u, v, c=gray):
        a.annotate('', (u, v), (x, y), arrowprops=dict(arrowstyle='-|>', lw=1.25, color=c, shrinkA=0, shrinkB=0, mutation_scale=10))
    txt(32, 60, '(a) 乗客の動線と乗車状況', 10.7, ink, 'bold', 'left')
    txt(2960, 60, 'ロックイン条件・開始20秒後', 10, ink, 'bold', 'right')
    for y in [126, 995]:
        a.axhline(y, xmin=0.01, xmax=0.99, color=grid, lw=0.9)
    for x, s, t in [(190, '0', '入口'), (865, '30', '左右を選択'), (1490, '55', '待機列に到着')]:
        txt(x, 210, 'X = ' + s, 12, B, 'bold')
        txt(x, 310, t, 10, ink, 'bold')
    txt(2500, 210, 'エスカレーター', 11, ink, 'bold')
    txt(2500, 310, '2列・20段')
    for y, col, k, t, n in [(485, O, Lane.DEVIATION, '左 D', 0), (750, B, Lane.CONVENTION, '右 C', 38)]:
        a.add_patch(Rectangle((1325, y - 104), 605, 208, fc=boxD if not n else boxC, ec=col, lw=1, ls='--' if not n else '-'))
        txt(1627, y - 40, f'待機 {n}人', 10.5, col, 'bold')
        if n:
            a.scatter([1411 + 24 * (i % 19) for i in range(n)], [y + 24 + 38 * (i // 19) for i in range(n)], s=8, c=col, lw=0)
        else:
            a.plot([1411, 1843], [y + 45] * 2, c=grid, lw=0.7)
        arr(870, 620, 1055, y, col)
        txt(1170, y, t, 10.5, col, 'bold')
        arr(1945, y, 2053, y, col)
        txt(2500, y - 58, f'乗車中 {len(riders[k])}人', 10.5, col, 'bold')
        for j in range(20):
            x = 2070 + 43 * j
            a.add_patch(Rectangle((x, y + 3), 43, 91, fc=light, ec='#bdbdbd', lw=0.55))
            if j in riders[k]:
                a.scatter(x + 21.5, y + 49, s=28, marker='s', c=col, lw=0)
    a.plot([185] * 2, [382, 842], c=B, lw=1.6)
    a.plot([865] * 2, [382, 842], c=gray, lw=1, ls='--')
    arr(200, 620, 850, 620)
    txt(520, 527, 'ホームを歩行', 10, ink, 'bold')
    txt(520, 708, '0.3秒ごとに到着', 9, gray)
    txt(2090, 922, '乗り口', 9, gray)
    arr(2230, 922, 2745, 922)
    txt(2870, 922, '降り口', 9, gray)
    txt(45, 922, '● 待機中\u3000■ 乗車中\u3000（各記号は1人）', 9, gray, 'normal', 'left')
    for i, ax in enumerate(parts(0.105, 0.33)):
        title(0.259 + 0.498 * i, 0.48, ['(b) 乗車中の左側割合 $p(t)$（%）', '(c) 待機人数（人）'][i])
        ax.set(xlim=(0, 120), xticks=range(0, 121, 20), ylim=(-2.5, 60 if i else 70), yticks=range(0, 61 if i else 71, 10), xlabel='経過時間（秒）')
        ax.axvline(20, ls=(0, (3, 3)), c='#818181', lw=1.05)
        ax.text(20, 1.025, '20秒', transform=ax.get_xaxis_transform(), ha='center', fontsize=8, color=gray)

        def series(j, f, c, ls, label):
            ax.plot([s.step / 10 for s in hist[j]], [f(s) for s in hist[j]], color=c, ls=ls, label=label, lw=1.4)
        if not i:
            series(1, lambda s: s.p_dev * 100, G, '-', '基準条件')
            series(0, lambda s: s.p_dev * 100, B, '--', 'ロックイン')
            ax.scatter(20, 100 * snap.p_dev, c=B, zorder=4, s=18)
            ax.annotate('9.1%', (20, 100 * snap.p_dev), (37, 17), color=B, weight='bold', arrowprops=dict(arrowstyle='-', lw=0.7, color=B))
            legend(ax, loc='upper right', bbox_to_anchor=(1, 0.91))
        else:
            series(0, lambda s: s.n_wait_conv, B, '-', 'ロックイン・右')
            series(0, lambda s: s.n_wait_dev, O, '--', 'ロックイン・左')
            series(1, lambda s: s.n_wait_conv, G, (0, (1, 1.4)), '基準条件・右')
            ax.scatter(20, 38, c=B, zorder=4, s=19)
            ax.scatter(20, 0, facecolors='white', edgecolors=O, marker='s', zorder=4, s=19)
            ax.text(6, 39, '38', color=B, weight='bold')
            legend(ax, loc='upper right', fontsize=8.3)
    export(1)


def figure2(raw):
    """社会規範と個人習慣の重みを別々に変える。"""
    page(3.16)
    a, b = parts(0.19, 0.59)
    for i, ax in enumerate([a, b]):
        title(0.263 + 0.496 * i, 0.935, ['(a) 左側採用率（%）', '(b) 試行間の標準偏差（ポイント）'][i])
        ax.set(xlim=(-0.1, 3.1), xticks=np.arange(0, 3.1, 0.5), ylim=(1, 15) if i else (-2, 56), yticks=np.arange(2, 15, 2) if i else range(0, 51, 10), xlabel='パラメータ値（' + beta + ' または ' + habit + '）')
    for exp, col, color, style, mark in [('exp2a_beta_s', 'beta_s', B, '-', 'o'), ('exp2b_beta_h', 'beta_h_mean', O, '--', 's')]:
        tab = raw[raw.experiment.eq(exp)].sort_values(col)
        x = tab[col].to_numpy()
        assert len(tab) == 31 and np.allclose(x, np.arange(31) / 10) and tab.n_runs.eq(50).all()
        y, sd, ci = [100 * tab['adoption_rate_' + k].to_numpy() for k in ['mean', 'std', 'ci95']]
        assert np.allclose(ci, 1.96 * sd / np.sqrt(50))
        a.fill_between(x, y - ci, y + ci, facecolor='#cbcbcb' if mark == 'o' else '#eeeeee', edgecolor='#9f9f9f', hatch=None if mark == 'o' else '/////', linewidth=0.42, zorder=1.6)
        a.plot(x, y, color=color, ls=style, lw=1.55, marker=mark, markevery=(0 if mark == 'o' else 1, 3), ms=3.7, mew=0.9, mfc=color if mark == 'o' else 'white', zorder=3)
        b.plot(x, sd, color=color, ls=style, lw=1.38, marker=mark, ms=3.3, mew=0.85, mfc=color if mark == 'o' else 'white')
    fig.legend([handle(B), handle(O, '--')], ['社会規範 ' + beta + '（' + habit + ' = 0）', '個人習慣 ' + habit + '（' + beta + ' = 0）'], ncol=2, loc='center', bbox_to_anchor=(0.5, 0.846))
    export(2)


def figure3(raw):
    """右側への集中と乗車完了時間の長さを濃淡で示す。"""
    page(3.23)
    source = raw[raw.experiment.eq('exp3_phase_2d')]
    assert len(source) == 256 and source.n_runs.eq(30).all()
    for i, l in enumerate([0.085, 0.58]):
        title(l + 0.161, 0.93, ['(a) 左側採用率（%）', '(b) 全員乗車完了時間（秒）'][i])
        ax = fig.add_axes([l, 0.19, 0.311, 0.665])
        ax.grid(False)
        tab = source.pivot(index='beta_h_mean', columns='beta_s', values=['adoption_rate_mean', 'total_time_sec_mean'][i]).sort_index().sort_index(axis=1)
        x = np.arange(16) / 5
        assert tab.shape == (16, 16) and np.allclose(tab.index, x) and np.allclose(tab.columns, x) and (not tab.isna().any().any())
        z = tab.to_numpy() * (1 if i else 100)
        edges = np.arange(17) / 5 - 0.1
        ax.pcolormesh(edges, edges, z, cmap=scale(i), vmin=62 if i else 0, vmax=116 if i else 51, shading='flat', edgecolor='face', linewidth=1.65, zorder=0.8)
        mesh = ax.pcolormesh(edges, edges, z, cmap=scale(i), vmin=62 if i else 0, vmax=116 if i else 51, shading='flat', edgecolor='face', linewidth=0.55)
        levels = [70, 85, 100] if i else [10, 25, 40]
        cs = ax.contour(x, x, z, levels=levels, colors=ink, linewidths=1.05)
        pts = [(1.65, 0.61), (1.04, 0.39), (0.53, 0.13)] if not i else [(0.62, 0.2), (1.08, 0.48), (1.68, 0.63)]
        cs.set_path_effects([pe.withStroke(linewidth=2.6, foreground='white'), pe.Normal()])
        labels = ax.clabel(cs, inline=True, inline_spacing=3, fmt=lambda n: f'{n:g}' + (' s' if i else '%'), fontsize=8.5, manual=pts)
        assert len(set((t.get_text() for t in labels))) == 3
        for t in labels:
            t.set_weight('bold')
            t.set_path_effects([pe.withStroke(linewidth=2, foreground='white')])
        ax.set(xlim=(-0.1, 3.1), ylim=(-0.1, 3.1), xticks=np.arange(0, 3.1, 0.5), yticks=np.arange(0, 3.1, 0.5), xlabel='社会規範の重み ' + beta, ylabel='個人習慣の平均 ' + habit)
        ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter('%g'))
        ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter('%g'))
        cb = fig.add_axes([l + 0.326, 0.19, 0.015, 0.665])
        cb.grid(False)
        bar = fig.colorbar(mesh, cax=cb, ticks=range(70, 111, 10) if i else range(0, 51, 10))
        bar.solids.set_rasterized(False)
        bar.solids.set_edgecolor('face')
        bar.solids.set_linewidth(0.42)
        for area in [ax, cb]:
            for s in area.spines.values():
                s.set_visible(True)
                s.set_linewidth(0.55)
    export(3)


def figure4():
    """初期誘導と習慣コストの低減を比較する。"""
    page(3.04)
    data = read(4)
    err = dict(ecolor=ink, elinewidth=0.85, capsize=2.6, capthick=0.85)
    for i, ax in enumerate(parts(0.195, 0.652)):
        title(0.263 + 0.496 * i, 0.933, ['(a) 初期配置人数と左側採用率（%）', '(b) 施策別の左側採用率（%）'][i])
        ax.xaxis.grid(False)
        if not i:
            tab = data.loc[[f'1_{k}' for k in range(10)]]
            ax.errorbar(range(10), tab.mean_pct, yerr=tab.ci_half_pp, color=B, marker='o', ms=4, **err)
            ax.set(xticks=range(10), xlabel='初期の左側人数（人）', ylim=(0, 40), yticks=range(0, 41, 10))
        else:
            tab = data.loc[['1_0', '1_6', '0.5_0', '0.5_6']]
            bars = ax.bar(range(4), tab.mean_pct, width=0.64, color=['white', '#efefef', '#cecece', '#5a5a5a'], edgecolor=ink, linewidth=0.9, yerr=tab.ci_half_pp, error_kw=dict(err, zorder=5))
            for rect, hatch in zip(bars, ['', '////', '....', '']):
                rect.set_hatch(hatch)
            for cap in bars.errorbar.lines[1]:
                cap.set_markerfacecolor(ink)
            for item in bars.errorbar.lines[1] + bars.errorbar.lines[2]:
                item.set_path_effects([pe.withStroke(linewidth=2.2, foreground='white'), pe.Normal()])
            for j, (_, r) in enumerate(tab.iterrows()):
                ax.text(j, r.mean_pct + r.ci_half_pp + 1.5, f'{r.mean_pct:.1f}%', weight='bold', ha='center', fontsize=9)
            ax.set(ylim=(0, 55), yticks=range(0, 51, 10))
            ax.set_xticks(range(4), ['無介入', '短期のみ', '長期のみ', '併用'])
    export(4)


def figure5():
    """実験5で条件を変えたときの採用率を比較する。"""
    page(2.94)
    data = read(5)
    for i, groups in enumerate([[('low', 'λ=0.2'), ('base', 'λ=0.4'), ('high', 'λ=0.8')], [('base', '$p_0$=0'), ('neutral', '$p_0$=0.5')], [('base', '式(8)'), ('fixed', '待機人数/20')]]):
        l = 0.052 + 0.331 * i
        ax = fig.add_axes([l, 0.2, 0.274, 0.535])
        title(l + 0.137, 0.93, ['(a) ノイズ尺度', '(b) 無人時の左側割合', '(c) 待ち列の定義'][i])
        for key, label in groups:
            j = {'base': 0, 'low': 1, 'high': 2, 'neutral': 1, 'fixed': 1}[key]
            tab = data.loc[[f'{key}_{k}' for k in range(7)]]
            color = [B, O, G][j]
            marker = ['o', 's', '^'][j]
            style = ['-', '--', '-.'][j]
            face = 'white' if j == 1 else color
            ax.errorbar(np.arange(7) / 2, tab.mean_pct, yerr=tab.ci_half_pp, color=color, marker=marker, mfc=face, ls=style, ms=4.4 if j else 4, lw=1.35, capsize=2, elinewidth=0.9, capthick=0.8)
            ax.plot([], [], color=color, ls=style, marker=marker, mfc=face, label=label, ms=4.2, lw=1.2)
        ax.set(ylim=(-2, 56), yticks=range(0, 51, 10), xlabel='社会規範の重み ' + beta)
        ax.set_xticks(np.arange(7) / 2, ['0', '0.5', '1', '1.5', '2', '2.5', '3'])
        ax.tick_params(axis='x', labelsize=8.2)
        ax.xaxis.grid(False)
        legend(ax, ncol=len(groups), loc='lower center', bbox_to_anchor=(0.5, 1.07), fontsize=8.2, handlelength=1.1, handletextpad=0.3, columnspacing=0.7, borderpad=0)
    export(5)


if __name__ == "__main__":
    out.mkdir(exist_ok=True, parents=True)
    raw = pd.read_csv(DATA / "experiment_summary.csv", encoding="utf-8-sig")
    figure1()
    figure2(raw)
    figure3(raw)
    figure4()
    figure5()
