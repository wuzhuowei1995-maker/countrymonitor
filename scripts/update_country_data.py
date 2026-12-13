#!/usr/bin/env python3
"""
美股 45 个单一国家/地区 ETF 全历史底顶分位 & 相关性矩阵自动更新脚本
========================================================================
核心口径（全历史 · 严格无未来函数）：
  1. 数据源: Yahoo Finance 前复权日线 (period="max")，完整保留各国上市首日至今历史
  2. 指标:
     - 250日均线偏离率 (bias250) 及其【全历史扩张分位】(0~100%)
     - BOLL(20, 2.0σ, ddof=1) 上下轨、%B 与突破状态
     - 5日 / 60日成交量比 (vol_ratio)
     - 距历史最高点回撤 (dd_ath)
  3. 相关性: 45国全重叠历史周收益率 Pearson 相关性矩阵 (min_periods=104周)
  4. 规则配置: 内置基于全历史回测标定的各国专属「起抄线 / 重仓线 / 逃顶机制」
  5. 输出: data/country_data.json
"""
import bisect
import json
import os
import warnings
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

OUTPUT_PATH = os.path.join("data", "country_data.json")
TZ_BJ = timezone(timedelta(hours=8))
MIN_HIST_DAYS = 250

COUNTRY_RULES = {
    # --- 北美 ---
    "SPY":  dict(name="美国",       region="北美",     cluster=5, alt="VOO/IVV",       buy_start=15, buy_heavy=5,  buy_tier="慢牛回调", sell_mode="trend",  sell_start=80, caution=True,  note="核心慢牛适合回调分批定投；≥95%后1年仍+20.3%(99%)，绝不机械逃顶"),
    "EWC":  dict(name="加拿大",     region="北美",     cluster=5, alt="FLCA",          buy_start=5,  buy_heavy=2,  buy_tier="极底档",   sell_mode="trend",  sell_start=80, caution=False, note="≤5%后1年+37.7%(85%)；高分位动量稳健不轻逃"),
    # --- 欧洲发达 ---
    "EWU":  dict(name="英国",       region="欧洲发达", cluster=1, alt="FLGB",          buy_start=5,  buy_heavy=2,  buy_tier="慎抄档",   sell_mode="trend",  sell_start=80, caution=True,  note="欧股高度联动，仅≤5%赔率尚可(+15.3%/61%)；高分位不轻逃"),
    "EWG":  dict(name="德国",       region="欧洲发达", cluster=1, alt="FLGR",          buy_start=10, buy_heavy=5,  buy_tier="标准档",   sell_mode="escape", sell_start=95, caution=False, note="≤10%起买(+18.1%/70%)；≥95%后半年-5.4%(21%)须逃顶"),
    "EWQ":  dict(name="法国",       region="欧洲发达", cluster=1, alt="FLFR",          buy_start=5,  buy_heavy=2,  buy_tier="慎抄档",   sell_mode="trend",  sell_start=80, caution=True,  note="与德国相关0.92，≤5%胜率61%偏一般，欧股仓位优先看德/爱/丹"),
    "EWL":  dict(name="瑞士",       region="欧洲发达", cluster=1, alt="FLSW",          buy_start=5,  buy_heavy=2,  buy_tier="极底档",   sell_mode="trend",  sell_start=80, caution=False, note="防守市场仅≤5%起买(+17.8%/73%)；≥95%后1年+9.7%(98%)不轻逃"),
    "EWN":  dict(name="荷兰",       region="欧洲发达", cluster=1, alt="-",             buy_start=5,  buy_heavy=2,  buy_tier="极底档",   sell_mode="trend",  sell_start=80, caution=False, note="≤5%后1年+18.4%(67%)；与法德高度联动避免重复"),
    "EWI":  dict(name="意大利",     region="欧洲发达", cluster=1, alt="FLIY",          buy_start=5,  buy_heavy=2,  buy_tier="慎抄档",   sell_mode="trend",  sell_start=80, caution=True,  note="≤5%后1年+14.1%(63%)；与法西相关0.86~0.88"),
    "EWP":  dict(name="西班牙",     region="欧洲发达", cluster=1, alt="-",             buy_start=5,  buy_heavy=2,  buy_tier="极底档",   sell_mode="trend",  sell_start=80, caution=False, note="≤5%后1年+22.5%(75%)；15-20%容易挨套勿早动手"),
    "EWD":  dict(name="瑞典",       region="欧洲发达", cluster=1, alt="-",             buy_start=2,  buy_heavy=2,  buy_tier="极底档",   sell_mode="escape", sell_start=95, caution=False, note="仅0-2%弹性强(+34.3%/64%)；≥95%后1年转负(-1.8%)需止盈"),
    "EDEN": dict(name="丹麦",       region="欧洲发达", cluster=1, alt="-",             buy_start=20, buy_heavy=5,  buy_tier="早抄档",   sell_mode="trend",  sell_start=80, caution=False, note="欧股慢牛优等生：≤20%即起买，≤5%胜率100%，≥95%后1年+20.2%不轻逃"),
    "ENOR": dict(name="挪威",       region="欧洲发达", cluster=5, alt="NORW",          buy_start=2,  buy_heavy=2,  buy_tier="慎抄档",   sell_mode="trend",  sell_start=80, caution=True,  note="能源属性强、抄底胜率偏低(<50%)，仅极端0-2%博弈"),
    "EFNL": dict(name="芬兰",       region="欧洲发达", cluster=1, alt="-",             buy_start=2,  buy_heavy=2,  buy_tier="极底档",   sell_mode="trend",  sell_start=80, caution=False, note="2-10%偏温吞，0-2%后1年+14.2%(86%)；高分位不轻逃"),
    "EIRL": dict(name="爱尔兰",     region="欧洲发达", cluster=1, alt="-",             buy_start=20, buy_heavy=5,  buy_tier="早抄档",   sell_mode="trend",  sell_start=80, caution=False, note="欧股强弹王：≤20%起买(+12.2%/79%)，≤5%后1年+36.7%(100%)"),
    "EWK":  dict(name="比利时",     region="欧洲发达", cluster=1, alt="-",             buy_start=10, buy_heavy=5,  buy_tier="标准档",   sell_mode="trend",  sell_start=80, caution=False, note="5-10%后1年+12.3%(77%)；高分位继续走强不轻逃"),
    "EWO":  dict(name="奥地利",     region="欧洲发达", cluster=1, alt="-",             buy_start=10, buy_heavy=5,  buy_tier="标准档",   sell_mode="trend",  sell_start=80, caution=False, note="≤10%后1年+20.4%(76%)，≤5%达+30.0%(78%)"),
    # --- 欧洲新兴 ---
    "EPOL": dict(name="波兰",       region="欧洲新兴", cluster=1, alt="-",             buy_start=10, buy_heavy=5,  buy_tier="标准档",   sell_mode="trend",  sell_start=80, caution=False, note="10-20%易套，但≤10%爆发(+34.0%/94%)、≤5%达+41.2%(99%)"),
    "GREK": dict(name="希腊",       region="欧洲新兴", cluster=1, alt="-",             buy_start=None, buy_heavy=None, buy_tier="避雷禁抄", sell_mode="trend", sell_start=80, caution=True, note="历史价值陷阱：≤5%后1年暴跌-28.0%(胜率13%)，禁止左侧抄底"),
    "TUR":  dict(name="土耳其",     region="欧洲新兴", cluster=4, alt="-",             buy_start=5,  buy_heavy=2,  buy_tier="极底档",   sell_mode="escape", sell_start=80, caution=False, note="仅≤5%起抄(+15.2%/76%)；≥80%后1年-10.6%(28%)必须清仓"),
    # --- 亚太发达 ---
    "EWJ":  dict(name="日本",       region="亚太发达", cluster=5, alt="FLJP/DXJ",      buy_start=2,  buy_heavy=2,  buy_tier="极底档",   sell_mode="trend",  sell_start=80, caution=False, note="仅0-2%胜率过硬(+16.4%/72%)；高分位趋势稳健不轻逃"),
    "EWA":  dict(name="澳大利亚",   region="亚太发达", cluster=5, alt="FLAU",          buy_start=10, buy_heavy=5,  buy_tier="标准档",   sell_mode="trend",  sell_start=80, caution=False, note="≤10%后1年+32.9%(85%)，≤5%达+50.2%(89%)；高分位不轻逃"),
    "ENZL": dict(name="新西兰",     region="亚太发达", cluster=5, alt="-",             buy_start=2,  buy_heavy=2,  buy_tier="极底档",   sell_mode="trend",  sell_start=80, caution=False, note="2-20%偏温吞，仅0-2%胜率高(+23.5%/95%)"),
    "EWH":  dict(name="中国香港",   region="亚太发达", cluster=8, alt="FLHK",          buy_start=15, buy_heavy=5,  buy_tier="早抄档",   sell_mode="trend",  sell_start=80, caution=False, note="≤15%起买，≤5%后1年+60.8%(100%)；与MCHI相关0.82勿重复"),
    "EWS":  dict(name="新加坡",     region="亚太发达", cluster=8, alt="-",             buy_start=20, buy_heavy=10, buy_tier="早抄档",   sell_mode="trend",  sell_start=80, caution=False, note="全场底区王者：≤20%起买(+18.5%/89%)，≤10%后1年+70.8%(100%)"),
    # --- 亚太新兴 ---
    "MCHI": dict(name="中国",       region="亚太新兴", cluster=8, alt="FXI/FLCH/ASHR", buy_start=2,  buy_heavy=2,  buy_tier="慎抄档",   sell_mode="escape", sell_start=95, caution=True,  note="2-15%区间历史均负，仅0-2%反弹(+9.4%/78%)；≥95%后1年-10.7%必逃"),
    "EWT":  dict(name="中国台湾",   region="亚太新兴", cluster=8, alt="FLTW",          buy_start=20, buy_heavy=5,  buy_tier="早抄档",   sell_mode="trend",  sell_start=80, caution=False, note="≤20%起买(+15.5%/80%)，≤5%后1年+55.6%(100%)；高分位不轻逃"),
    "EWY":  dict(name="韩国",       region="亚太新兴", cluster=8, alt="FLKR",          buy_start=5,  buy_heavy=2,  buy_tier="极底档",   sell_mode="trend",  sell_start=80, caution=False, note="5-20%胜率仅5~6成，等≤5%爆发(+41.2%/81%)；高分位不轻逃"),
    "INDA": dict(name="印度",       region="亚太新兴", cluster=7, alt="FLIN/EPI",      buy_start=15, buy_heavy=5,  buy_tier="早抄档",   sell_mode="trend",  sell_start=80, caution=False, note="≤15%起买(+12.8%/84%)，≤5%后1年+35.7%(99%)；≥95%仍+13.1%不轻逃"),
    "EIDO": dict(name="印尼",       region="亚太新兴", cluster=7, alt="IDX",           buy_start=15, buy_heavy=5,  buy_tier="早抄档",   sell_mode="escape", sell_start=80, caution=False, note="典型箱体波段王：≤15%起买、≤5%胜率99%；≥80%后1年-8.3%铁律逃顶"),
    "THD":  dict(name="泰国",       region="亚太新兴", cluster=7, alt="-",             buy_start=15, buy_heavy=5,  buy_tier="早抄档",   sell_mode="escape", sell_start=80, caution=False, note="纯箱体波段：≤15%起买、≤5%胜率100%；≥80%后1年-6.4%(11%)铁律逃顶"),
    "EWM":  dict(name="马来西亚",   region="亚太新兴", cluster=7, alt="-",             buy_start=15, buy_heavy=5,  buy_tier="早抄档",   sell_mode="trend",  sell_start=80, caution=False, note="东盟独立性高(vs SPY 0.41)，≤15%后1年+33.0%(95%)，高分位不轻逃"),
    "EPHE": dict(name="菲律宾",     region="亚太新兴", cluster=7, alt="-",             buy_start=5,  buy_heavy=2,  buy_tier="极底档",   sell_mode="escape", sell_start=80, caution=False, note="仅≤5%起抄(+17.8%/97%)；≥80%转负、≥95%后1年-12.8%(1%)必逃"),
    "VNM":  dict(name="越南",       region="亚太新兴", cluster=6, alt="-",             buy_start=2,  buy_heavy=2,  buy_tier="极底档",   sell_mode="escape", sell_start=80, caution=False, note="全市场独立孤岛；仅0-2%起抄(+22.5%/89%)，≥80%后1年转负必逃"),
    # --- 拉丁美洲 ---
    "EWZ":  dict(name="巴西",       region="拉美",     cluster=4, alt="FLBR",          buy_start=15, buy_heavy=5,  buy_tier="早抄档",   sell_mode="trend",  sell_start=80, caution=False, note="≤15%起买(+19.5%)，≤5%后1年+97.6%(100%)；≥95%仍+23.0%不轻逃"),
    "EWW":  dict(name="墨西哥",     region="拉美",     cluster=4, alt="FLMX",          buy_start=15, buy_heavy=5,  buy_tier="早抄档",   sell_mode="trend",  sell_start=80, caution=False, note="≤15%起买(+19.2%)，≤5%后1年+56.0%(98%)；高分位不轻逃"),
    "ARGT": dict(name="阿根廷",     region="拉美",     cluster=4, alt="-",             buy_start=20, buy_heavy=5,  buy_tier="早抄档",   sell_mode="trend",  sell_start=80, caution=False, note="高弹性轻仓博弈：≤5%半年+33.0%(100%)，0-2%后1年+78.2%(100%)"),
    "ECH":  dict(name="智利",       region="拉美",     cluster=4, alt="-",             buy_start=5,  buy_heavy=2,  buy_tier="极底档",   sell_mode="escape", sell_start=90, caution=False, note="5-20%偏弱，仅≤5%起抄(+28.9%/81%)；≥90%后半年-3.4%需逃顶"),
    "EPU":  dict(name="秘鲁",       region="拉美",     cluster=4, alt="-",             buy_start=10, buy_heavy=5,  buy_tier="标准档",   sell_mode="trend",  sell_start=80, caution=False, note="≤10%后1年+28.4%(92%)，≤5%达+36.0%(93%)；高分位动量极强"),
    "COLO": dict(name="哥伦比亚",   region="拉美",     cluster=4, alt="-",             buy_start=15, buy_heavy=5,  buy_tier="慎抄档",   sell_mode="trend",  sell_start=80, caution=True,  note="越深跌反而越弱(0-2%为负)，不宜左侧重仓抄底"),
    # --- 中东非洲 ---
    "EIS":  dict(name="以色列",     region="中东非洲", cluster=5, alt="ISRA",          buy_start=15, buy_heavy=5,  buy_tier="慎抄档",   sell_mode="trend",  sell_start=80, caution=True,  note="极底胜率仅42%~50%，反而是高位动量极强(≥95%后1年+35.8%)"),
    "KSA":  dict(name="沙特",       region="中东非洲", cluster=3, alt="FLSA",          buy_start=10, buy_heavy=5,  buy_tier="标准档",   sell_mode="trend",  sell_start=80, caution=False, note="超低相关孤岛(vs SPY 0.36)：≤10%起买(+18.1%/92%)，≤5%达+25.4%(97%)"),
    "UAE":  dict(name="阿联酋",     region="中东非洲", cluster=2, alt="-",             buy_start=15, buy_heavy=5,  buy_tier="早抄档",   sell_mode="trend",  sell_start=80, caution=False, note="海湾独立阵营：≤15%起买，≤10%胜率100%；≥95%后1年+15.9%不轻逃"),
    "QAT":  dict(name="卡塔尔",     region="中东非洲", cluster=2, alt="-",             buy_start=10, buy_heavy=5,  buy_tier="标准档",   sell_mode="escape", sell_start=90, caution=False, note="超低相关孤岛：≤10%起买(+16.3%/78%)；≥90%后1年转弱、≥95%跌-5.6%必逃"),
    "KWT":  dict(name="科威特",     region="中东非洲", cluster=3, alt="-",             buy_start=5,  buy_heavy=2,  buy_tier="慎抄档",   sell_mode="escape", sell_start=90, caution=True,  note="全市场最独立(均相关0.34)但弹性小；≥90%后1年转负需止盈"),
    "EZA":  dict(name="南非",       region="中东非洲", cluster=4, alt="FLZA",          buy_start=10, buy_heavy=5,  buy_tier="标准档",   sell_mode="trend",  sell_start=80, caution=False, note="≤10%后1年+25.7%(80%)，≤5%达+34.0%(81%)；高分位不轻逃"),
}

CLUSTER_NAMES = {
    1: "阵营1·泛欧15国",
    2: "阵营2·海湾(阿/卡)",
    3: "阵营3·海湾(沙/科)",
    4: "阵营4·拉美/南非/土",
    5: "阵营5·美加澳日以挪",
    6: "阵营6·越南孤岛",
    7: "阵营7·南亚/东盟",
    8: "阵营8·东亚中港台韩新",
}


def expanding_rank_pct(series: pd.Series, min_periods: int = MIN_HIST_DAYS) -> pd.Series:
    vals = series.values.astype(float)
    out = np.full(len(vals), np.nan)
    sorted_hist = []
    for i, v in enumerate(vals):
        if np.isnan(v):
            continue
        bisect.insort_right(sorted_hist, v)
        m = len(sorted_hist)
        if m >= min_periods:
            out[i] = (bisect.bisect_right(sorted_hist, v) / m) * 100.0
    return pd.Series(out, index=series.index)


def download_all_etfs(tickers: list[str]) -> dict[str, pd.DataFrame]:
    raw = yf.download(
        tickers=tickers, period="max", auto_adjust=True,
        progress=False, group_by="ticker", threads=True,
    )
    data_map = {}
    for tk in tickers:
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                if tk in raw.columns.get_level_values(0):
                    df = raw[tk].copy()
                elif tk in raw.columns.get_level_values(1):
                    df = raw.xs(tk, axis=1, level=1).copy()
                else:
                    continue
            else:
                df = raw.copy()
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"]).query("Close > 0").sort_index()
            if len(df) < 300:
                continue
            df.index = pd.to_datetime(df.index).tz_localize(None)
            data_map[tk] = df
        except Exception as exc:
            print(f"[WARN] {tk} 下载异常: {exc}")
    return data_map


def compute_payload(data_map: dict[str, pd.DataFrame]) -> dict:
    close_df = pd.DataFrame({tk: df["Close"] for tk, df in data_map.items()}).sort_index()
    ret_w = close_df.resample("W-FRI").last().pct_change()
    corr_w = ret_w.corr(min_periods=104)

    corr_dict = {}
    for tk in corr_w.columns:
        corr_dict[tk] = {
            other: round(float(val), 3)
            for other, val in corr_w[tk].items()
            if pd.notna(val)
        }

    items = []
    latest_dates = []
    for tk, df in data_map.items():
        cfg = COUNTRY_RULES[tk]
        c = df["Close"]
        v = df["Volume"]

        ma250 = c.rolling(250).mean()
        bias250 = (c - ma250) / ma250 * 100.0
        bias_pct = expanding_rank_pct(bias250, min_periods=MIN_HIST_DAYS)

        ma20 = c.rolling(20).mean()
        std20 = c.rolling(20).std(ddof=1)
        bb_hi = ma20 + 2.0 * std20
        bb_lo = ma20 - 2.0 * std20
        pct_b = (c - bb_lo) / (bb_hi - bb_lo).replace(0, np.nan) * 100.0

        vol_ratio = v.rolling(5).mean() / v.rolling(60).mean().replace(0, np.nan)
        dd_ath = (c / c.cummax() - 1.0) * 100.0

        last_c = float(c.iloc[-1])
        prev_c = float(c.iloc[-2]) if len(c) >= 2 else last_c
        chg_pct = (last_c / prev_c - 1.0) * 100.0 if prev_c > 0 else 0.0

        last_dt = df.index[-1].strftime("%Y-%m-%d")
        latest_dates.append(last_dt)
        start_ym = df.index[0].strftime("%Y-%m")
        years = round((df.index[-1] - df.index[0]).days / 365.25, 1)

        s_corr = corr_w[tk].drop(index=tk).dropna()
        avg_corr = round(float(s_corr.mean()), 2) if len(s_corr) > 0 else None
        top3 = [{"t": k, "c": round(float(val), 2)} for k, val in s_corr.sort_values(ascending=False).head(3).items()]

        items.append({
            "ticker": tk,
            "name": cfg["name"],
            "region": cfg["region"],
            "cluster": cfg["cluster"],
            "cluster_name": CLUSTER_NAMES[cfg["cluster"]],
            "alt": cfg["alt"],
            "start_ym": start_ym,
            "years": years,
            "date": last_dt,
            "close": round(last_c, 2),
            "chg_pct": round(chg_pct, 2),
            "ma250": round(float(ma250.iloc[-1]), 2) if pd.notna(ma250.iloc[-1]) else None,
            "bias250": round(float(bias250.iloc[-1]), 2) if pd.notna(bias250.iloc[-1]) else None,
            "bias_pct": round(float(bias_pct.iloc[-1]), 1) if pd.notna(bias_pct.iloc[-1]) else None,
            "dd_ath": round(float(dd_ath.iloc[-1]), 1) if pd.notna(dd_ath.iloc[-1]) else None,
            "bb_lo": round(float(bb_lo.iloc[-1]), 2) if pd.notna(bb_lo.iloc[-1]) else None,
            "bb_hi": round(float(bb_hi.iloc[-1]), 2) if pd.notna(bb_hi.iloc[-1]) else None,
            "pct_b": round(float(pct_b.iloc[-1]), 1) if pd.notna(pct_b.iloc[-1]) else None,
            "vol_ratio": round(float(vol_ratio.iloc[-1]), 2) if pd.notna(vol_ratio.iloc[-1]) else None,
            "avg_corr": avg_corr,
            "corr_spy": round(float(corr_w.loc[tk, "SPY"]), 2) if ("SPY" in corr_w.columns and pd.notna(corr_w.loc[tk, "SPY"])) else None,
            "top_corr": top3,
            "buy_start": cfg["buy_start"],
            "buy_heavy": cfg["buy_heavy"],
            "buy_tier": cfg["buy_tier"],
            "sell_mode": cfg["sell_mode"],
            "sell_start": cfg["sell_start"],
            "caution": cfg["caution"],
            "note": cfg["note"],
        })

    items.sort(key=lambda x: x["bias_pct"] if x["bias_pct"] is not None else 999.0)
    return {
        "schema_version": 1,
        "updated_at_bjt": datetime.now(TZ_BJ).strftime("%Y-%m-%d %H:%M:%S"),
        "latest_market_date": max(latest_dates) if latest_dates else "",
        "count": len(items),
        "clusters": CLUSTER_NAMES,
        "items": items,
        "corr_matrix": corr_dict,
    }


def main():
    tickers = list(COUNTRY_RULES.keys())
    data_map = download_all_etfs(tickers)
    if len(data_map) < 20:
        raise RuntimeError(f"有效国家 ETF 数量不足: {len(data_map)}")
    payload = compute_payload(data_map)
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    print(f"[OK] 已生成 {OUTPUT_PATH} | 共 {payload['count']} 国 | 最新美股交易日 {payload['latest_market_date']}")


if __name__ == "__main__":
    main()
