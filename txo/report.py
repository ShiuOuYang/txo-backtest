"""Build reports/report.html from dev.pkl + final.pkl + data quality. No strategy logic here."""
import base64, html, io, json, pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .config import SEGMENTS
from .data import CLEAN
from .research import KINDS, MARK, OUT
from .stats import summary

plt.rcParams.update({"font.family": ["WenQuanYi Zen Hei"], "axes.unicode_minus": False, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2",
                     "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e7e7e7", "axes.axisbelow": True})
BLUE, ORANGE = "#257de0", "#f47230"
NAME = {"monthly": "月選", "weekly": "週選"}
SEG = {"dev": "開發", "val": "驗證", "test": "最終測試"}
pct = lambda x: "–" if x is None or not np.isfinite(x) else f"{x * 100:+.1f}%"


def img(fig, alt):
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{base64.b64encode(b.getvalue()).decode()}">'


def table(df):
    return '<div class="s">' + df.to_html(index=False, border=0, escape=True) + "</div>"


def criteria(kind, R, grid):
    m, bm, x2, alt = (summary(R[kind, "test", v][0]) for v in ("main", "benchmark", "cost_x2", "alt_close"))
    g = grid[grid.kind == kind]["mean"]
    share = float((g > 0).mean())
    n = m["n"]
    G = lambda s, k: s.get(k, np.nan)
    rows = [("1 交易筆數 ≥ 30", str(n), n >= 30),
            ("2 平均報酬 > 0，且單邊 95% 下界 > 0", f"{pct(G(m,'mean'))}，下界 {pct(G(m,'lower95'))}", G(m, "mean") > 0 and G(m, "lower95") > 0),
            ("3 獲利因子 ≥ 1.2", f"{G(m,'pf'):.2f}", G(m, "pf") >= 1.2),
            ("4 最大回撤 ≤ 20%", f"{G(m,'maxdd')*100:.1f}%", G(m, "maxdd") <= .2),
            ("5 手續費與滑價加倍後平均 > 0", pct(G(x2, "mean")), G(x2, "mean") > 0),
            ("6 拿掉最賺的一筆後平均 > 0", pct(G(m, "ex_best")), G(m, "ex_best") > 0),
            ("7 高於「不看隱波」對照組", f"{pct(G(m,'mean'))} 對 {pct(G(bm,'mean'))}（{bm['n']} 筆）", G(m, "mean") > G(bm, "mean")),
            ("8 T+1 收盤成交版本平均 > 0", pct(G(alt, "mean")), G(alt, "mean") > 0),
            ("附加 27 組參數至少 70% 為正（開發＋驗證）", f"{share*100:.0f}%", share >= .7)]
    verdict = "無法判斷" if n < 30 else "過關" if all(r[2] for r in rows) else "未過關"
    return verdict, pd.DataFrame([(a, b, "✓ 符合" if c else "✗ 不符合") for a, b, c in rows], columns=["標準", "結果", "判定"])


def main():
    dev, fin = (pickle.load((OUT / f).open("rb")) for f in ("dev.pkl", "final.pkl"))
    R = {**dev["res"], **fin["res"]}
    grid, h = dev["grid"], []
    verdicts = {k: criteria(k, R, grid) for k in KINDS}
    h.append("<h1>台指選擇權低隱波買跨式：回測報告</h1><p class=m>規則見 SPEC.md。僅為歷史研究，不構成投資建議。</p>")
    h.append("<h2>結論</h2><ul>" + "".join(f"<li><b>{NAME[k]}：{verdicts[k][0]}</b></li>" for k in KINDS) + "</ul>")
    for k in KINDS:
        h.append(f"<h2>{NAME[k]}：過關標準（最終測試 2023-01 至 2026-11）</h2>" + table(verdicts[k][1]))
    rows = []
    for k in KINDS:
        for s in SEG:
            m = summary(R[k, s, "main"][0]); b = summary(R[k, s, "benchmark"][0])
            if m["n"]:
                rows.append((NAME[k], SEG[s], m["n"], pct(m["mean"]), pct(m["median"]), f"{m['win']*100:.0f}%", f"{m['pf']:.2f}",
                             f"{m['maxdd']*100:.1f}%", pct(m["total"]), f"{m['ntd']:,.0f}", b["n"], pct(b["mean"])))
            else:
                rows.append((NAME[k], SEG[s], 0, *["–"] * 7, b["n"], pct(b.get("mean", np.nan))))
    h.append("<h2>各區段績效（扣除成本）</h2><p>報酬＝淨損益 ÷ 進場權利金。累積報酬以每筆投入權益 2% 計。</p>" + table(pd.DataFrame(rows, columns=[
        "策略", "區段", "筆數", "平均報酬", "中位數", "勝率", "獲利因子", "最大回撤", "累積報酬", "固定 1 組損益 (NT$)", "對照組筆數", "對照組平均"])))
    fig, ax = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True)
    for a, k in zip(ax, KINDS):
        for v, c, l in (("main", BLUE, "低隱波才買"), ("benchmark", ORANGE, "每期都買（對照）")):
            ts = [R[k, s, v][0] for s in SEG]
            t = pd.concat([x for x in ts if len(x)])
            a.plot(pd.to_datetime(t.exit), (np.cumprod(1 + .02 * t.ret) - 1) * 100, color=c, lw=2, label=l)
        a.axhline(0, color="#c2c2c2", lw=1)
        for s in ("val", "test"):
            a.axvline(pd.Timestamp(SEGMENTS[k][s][0]), color="#666666", lw=1, ls=":")
            a.text(pd.Timestamp(SEGMENTS[k][s][0]), 1.0, " " + SEG[s], transform=a.get_xaxis_transform(), va="top", color="#666666")
        a.set_title(NAME[k], loc="left"); a.set_ylabel("累積報酬 (%)"); a.legend(frameon=False, loc="lower left")
    h.append("<h2>權益曲線</h2>" + img(fig, "月選與週選的累積報酬，策略與對照組"))
    yr = []
    for k in KINDS:
        t = pd.concat([R[k, s, "main"][0] for s in SEG if len(R[k, s, "main"][0])])
        for y, g in t.groupby(t.entry.str[:4]):
            yr.append((NAME[k], y, len(g), pct(g.ret.mean()), f"{(g.ret>0).mean()*100:.0f}%", f"{g.pnl_ntd.sum():,.0f}"))
    h.append("<h2>分年績效</h2><details><summary>展開</summary>" + table(pd.DataFrame(yr, columns=["策略", "年", "筆數", "平均報酬", "勝率", "固定 1 組損益 (NT$)"])) + "</details>")
    g = grid.copy(); g["kind"] = g.kind.map(NAME)
    for c in ("iv_pct", "stop", "take"):
        g[c] = (g[c] * 100).round().astype(int).astype(str) + "%"
    g["mean"] = g["mean"].map(pct)
    g.columns = ["策略", "隱波門檻", "停損", "停利", "筆數", "平均報酬"]
    h.append("<h2>參數敏感度（開發＋驗證，全部 27 組）</h2><details><summary>展開</summary>" + table(g) + "</details>")
    rows = [(NAME[k], SEG[s], pct(summary(R[k, s, "main"][0]).get("mean", np.nan)), pct(summary(R[k, s, "cost_x2"][0]).get("mean", np.nan)),
             pct(summary(R[k, s, "alt_close"][0]).get("mean", np.nan))) for k in KINDS for s in SEG]
    h.append("<h2>成本與成交假設壓力測試（平均每筆報酬）</h2>" + table(pd.DataFrame(rows, columns=["策略", "區段", "主要假設", "成本加倍", "T+1 收盤成交"])))
    la = pd.DataFrame([(NAME[x["kind"]], x["start"] + " ~ " + x["end"], "、".join(x["cuts"]) or "無決策", len(x["violations"]),
                        "是" if x["cheater_caught"] else "否") for x in dev["lookahead"] + fin.get("lookahead", [])],
                      columns=["策略", "真實資料區間", "切點", "違規數", "故意偷看的版本被抓到"])
    h.append("<h2>偷看未來資料檢查</h2><p>在每個切點截斷或隨機竄改之後的價格，重算訊號與決策；切點以前的結果必須完全相同。</p>" + table(la))
    q = pd.read_csv(CLEAN / "quality.csv")
    q.columns = ["檔案", "原始列", "日盤列", "重複列", "負價格列", "開高低收矛盾（已排除）"]
    nt = [(NAME[k], SEG[s], n[1], n[0], n[2], n[3]) for (k, s, v), (_, ns) in R.items() if v == "main" for n in ns]
    h.append("<h2>資料品質與缺價</h2>" + table(q) + (table(pd.DataFrame(nt, columns=["策略", "區段", "事件", "日期", "合約", "履約價"])) if nt else "<p>主策略沒有遇到缺價。</p>"))
    h.append(open(OUT / "limits.html").read() if (OUT / "limits.html").exists() else "")
    for k in KINDS:
        t = pd.concat([R[k, s, "main"][0].assign(segment=s) for s in SEG if len(R[k, s, "main"][0])])
        t.to_csv(OUT / f"trades_{k}.csv", index=False)
    h.append(f"<h2>執行紀錄</h2><pre>{html.escape(MARK.read_text())}</pre>")
    css = ("body{font:16px/1.7 system-ui,'Noto Sans TC',sans-serif;color:#191919;max-width:960px;margin:auto;padding:20px}"
           "h2{margin-top:2em;font-size:1.25em}img{width:100%}.s{overflow-x:auto}table{border-collapse:collapse;font-size:14px;"
           "font-variant-numeric:tabular-nums}th,td{padding:6px 10px;border-bottom:1px solid #e7e7e7;text-align:left;white-space:nowrap}"
           ".m{color:#666}pre{overflow-x:auto;font-size:13px}")
    (OUT / "report.html").write_text('<!DOCTYPE html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" '
                                     f'content="width=device-width"><title>TXO 回測報告</title><style>{css}</style>' + "".join(h) + "</html>")
    for k in KINDS:
        print(k, verdicts[k][0]); print(verdicts[k][1].to_string(index=False))


if __name__ == "__main__":
    main()
