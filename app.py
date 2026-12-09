import streamlit as st
import pandas as pd
import numpy as np
import math
import random
import re
from collections import Counter, defaultdict
from io import BytesIO

st.set_page_config(page_title="Thai Lottery Research Lab", page_icon="📊", layout="wide")

ALIASES = {
    "last_two_digits": "two", "two": "two", "back2": "two",
    "front_three_digits": "front3", "three_first": "front3",
    "front3": "front3", "front_three": "front3",
    "last_three_digits": "back3", "three_last": "back3",
    "back3": "back3", "last_three": "back3",
}

METHOD_LABELS = {
    "expanding_frequency": "ความถี่สะสม",
    "recent_20": "ความถี่ 20 งวด",
    "recent_50": "ความถี่ 50 งวด",
    "recent_100": "ความถี่ 100 งวด",
    "overdue": "เลขห่างหาย",
    "digit_independent": "ความถี่แยกหลัก",
    "hybrid_20_100": "ผสม 20/100 งวด",
    "hybrid_long_recent": "ผสมระยะยาว/สั้น",
    "random_simulation": "สุ่มจำลอง",
}
TARGETS = [
    ("two", 2, "เลขท้าย 2 ตัว"),
    ("front3", 3, "เลขหน้า 3 ตัว"),
    ("back3", 3, "เลขท้าย 3 ตัว"),
]

def norm_prize(s):
    s = re.sub(r"[^a-z0-9]+", "_", str(s or "").strip().lower()).strip("_")
    return ALIASES.get(s, s)

def load_draws(df):
    required = {"draw_date", "prize", "number"}
    if not required.issubset(df.columns):
        raise ValueError("CSV ต้องมีคอลัมน์ draw_date, prize, number")
    d = df.copy()
    d["draw_date"] = pd.to_datetime(d["draw_date"], errors="coerce")
    d["prize_norm"] = d["prize"].map(norm_prize)
    d["number"] = d["number"].astype(str).str.strip()
    d = d.dropna(subset=["draw_date"])
    d = d[d["number"].str.fullmatch(r"\d+", na=False)]
    d["draw_date"] = d["draw_date"].dt.strftime("%Y-%m-%d")
    grouped = defaultdict(list)
    for row in d.itertuples(index=False):
        grouped[row.draw_date].append((row.prize_norm, row.number))
    return dict(sorted(grouped.items())), d

def target_outcomes(draws, prize_key, width):
    dates, outcomes = [], []
    for date, records in draws.items():
        vals = [n.zfill(width) for p, n in records if p == prize_key and len(n) <= width]
        vals = [n for n in vals if len(n) == width]
        if vals:
            dates.append(date)
            outcomes.append(sorted(set(vals)))
    return dates, outcomes

def rank_all(scores):
    return sorted(scores, key=lambda x: (-scores[x], x))

def model_scores(history, universe, method):
    n = len(history)
    flat = [x for draw in history for x in draw]
    counts = Counter(flat)
    scores = {x: 0.0 for x in universe}
    if method == "uniform":
        return {x: 1.0 for x in universe}
    if method == "expanding_frequency":
        for x in universe: scores[x] = counts[x] + 0.5
    elif method.startswith("recent_"):
        window = int(method.split("_")[1])
        recent = Counter(x for d in history[-window:] for x in d)
        for x in universe: scores[x] = recent[x] + 0.5
    elif method == "overdue":
        last_seen = {}
        for i, draw in enumerate(history):
            for x in draw: last_seen[x] = i
        for x in universe:
            gap = n if x not in last_seen else n - 1 - last_seen[x]
            scores[x] = gap + 1.0
    elif method == "digit_independent":
        width = len(universe[0])
        pos = [Counter() for _ in range(width)]
        for x in flat:
            for j, ch in enumerate(x): pos[j][ch] += 1
        for x in universe:
            s = 1.0
            for j, ch in enumerate(x):
                s *= (pos[j][ch] + 0.5) / (len(flat) + 5.0)
            scores[x] = s
    elif method == "hybrid_20_100":
        c20 = Counter(x for d in history[-20:] for x in d)
        c100 = Counter(x for d in history[-100:] for x in d)
        for x in universe:
            scores[x] = 0.5 * (c20[x] + 0.5) + 0.5 * (c100[x] + 0.5)
    elif method == "hybrid_long_recent":
        c20 = Counter(x for d in history[-20:] for x in d)
        for x in universe:
            long_rate = (counts[x] + 0.5) / (len(flat) + 0.5 * len(universe))
            short_rate = (c20[x] + 0.5) / (sum(c20.values()) + 0.5 * len(universe))
            scores[x] = 0.5 * long_rate + 0.5 * short_rate
    else:
        raise ValueError("Unknown method: " + method)
    return scores

def random_hit_probability(k, n_universe, n_actual):
    # Exact probability that a uniform sample of k distinct values hits >=1 of m actual values.
    if k <= 0 or n_actual <= 0: return 0.0
    if k > n_universe - n_actual: return 1.0
    miss = math.comb(n_universe - n_actual, k) / math.comb(n_universe, k)
    return 1.0 - miss

def evaluate(dates, outcomes, width, min_history, topks, simulations, seed):
    universe = [str(i).zfill(width) for i in range(10 ** width)]
    methods = ["expanding_frequency", "recent_20", "recent_50", "recent_100",
               "overdue", "digit_independent", "hybrid_20_100", "hybrid_long_recent"]
    hits = {m: {k: 0 for k in topks} for m in methods}
    evaluated = len(outcomes) - min_history
    rng = random.Random(seed)
    random_hits = {k: 0.0 for k in topks}
    for t in range(min_history, len(outcomes)):
        history, actual = outcomes[:t], set(outcomes[t])
        for method in methods:
            ranked = rank_all(model_scores(history, universe, method))
            for k in topks:
                if actual.intersection(ranked[:k]): hits[method][k] += 1
        for k in topks:
            sim_hits = 0
            for _ in range(simulations):
                if actual.intersection(rng.sample(universe, k)): sim_hits += 1
            random_hits[k] += sim_hits / simulations
    rows = []
    for method in methods + ["random_simulation"]:
        for k in topks:
            expected = sum(random_hit_probability(k, len(universe), len(set(o)))
                           for o in outcomes[min_history:]) / evaluated
            rate = (random_hits[k] / evaluated if method == "random_simulation"
                    else hits[method][k] / evaluated)
            rows.append({
                "ความกว้าง": width,
                "วิธี": METHOD_LABELS[method],
                "method_key": method,
                "Top_K": k,
                "งวดทดสอบ": evaluated,
                "อัตราถูกอย่างน้อย 1 เลข": rate,
                "โอกาสสุ่มคาดหวัง": expected,
                "ส่วนต่างจากสุ่ม": rate - expected,
                "จำนวนงวดที่เข้า": (round(random_hits[k], 2) if method == "random_simulation" else hits[method][k])
            })
    return pd.DataFrame(rows)

def fmt_pct(v):
    return f"{v*100:.2f}%"

st.title("📊 Thai Lottery Research Lab")
st.caption("ระบบทดสอบสูตรสถิติหวยรัฐบาลไทยย้อนหลัง | เครื่องมือวิจัย ไม่ใช่เครื่องทำนายเลขถูกรางวัล")
with st.expander("วิธีใช้และรูปแบบไฟล์ CSV", expanded=False):
    st.markdown("""
    1. เตรียมไฟล์ CSV ที่มีคอลัมน์ `draw_date`, `prize`, `number`
    2. วันที่ใช้รูปแบบ YYYY-MM-DD และเลขต้องเก็บเป็นข้อความเพื่อรักษาเลขศูนย์นำหน้า
    3. ค่า prize ที่รองรับ: `two`, `front3`, `back3` (มีชื่อ alias ภาษาอังกฤษตามโค้ดต้นฉบับ)
    4. เลือกจำนวนงวดเริ่มต้นและจำนวนครั้งสุ่ม แล้วกด **เริ่มทดสอบ**
    5. ผลเป็นการทดสอบย้อนหลัง ไม่รับประกันผลในอนาคต
    """)
    sample = pd.DataFrame([
        ["2026-01-02", "two", "16"],
        ["2026-01-02", "front3", "347"],
        ["2026-01-02", "back3", "892"],
    ], columns=["draw_date", "prize", "number"])
    st.dataframe(sample, hide_index=True, use_container_width=True)
    st.download_button("ดาวน์โหลด CSV ตัวอย่าง", sample.to_csv(index=False).encode("utf-8-sig"),
                       "lottery_sample.csv", "text/csv")

uploaded = st.file_uploader("อัปโหลดข้อมูลหวยย้อนหลัง (.csv)", type=["csv"])
if uploaded:
    try:
        raw = pd.read_csv(uploaded, dtype={"number": str})
        draws, cleaned = load_draws(raw)
        st.success(f"อ่านข้อมูลได้ {len(draws):,} งวด | {len(cleaned):,} แถว")
        c1, c2, c3 = st.columns(3)
        c1.metric("งวดแรก", min(draws) if draws else "-")
        c2.metric("งวดล่าสุด", max(draws) if draws else "-")
        c3.metric("แถวข้อมูล", f"{len(cleaned):,}")
        with st.expander("ตรวจสอบข้อมูลที่อัปโหลด"):
            st.dataframe(cleaned.head(30), use_container_width=True)
            st.write("ประเภท prize ที่พบ:", sorted(cleaned["prize_norm"].unique().tolist()))
        st.divider()
        left, mid, right = st.columns(3)
        min_history = left.number_input("จำนวนงวดประวัติขั้นต่ำ", min_value=1, max_value=1000, value=80)
        simulations = mid.number_input("จำนวนครั้งสุ่มต่อการทดสอบ", min_value=100, max_value=20000, value=1000, step=100)
        seed = right.number_input("Random seed", min_value=0, max_value=999999999, value=20261209)
        selected = st.multiselect("ประเภทรางวัลที่ต้องการทดสอบ",
                                  [label for _, _, label in TARGETS],
                                  default=[label for _, _, label in TARGETS])
        if st.button("🚀 เริ่มทดสอบ Walk-forward", type="primary", use_container_width=True):
            all_results, audit = [], []
            target_map = {label: (key, width) for key, width, label in TARGETS}
            progress = st.progress(0)
            for idx, label in enumerate(selected):
                key, width = target_map[label]
                dates, outcomes = target_outcomes(draws, key, width)
                if not outcomes:
                    audit.append(f"{label}: ไม่พบข้อมูลที่ตรงกับประเภทและความยาวเลข")
                else:
                    mh = min(int(min_history), max(1, len(outcomes)-1))
                    result = evaluate(dates, outcomes, width, mh, [1, 5, 10, 20], int(simulations), int(seed))
                    result.insert(0, "ประเภทรางวัล", label)
                    all_results.append(result)
                    audit.append(f"{label}: {len(outcomes)} งวดข้อมูล | ทดสอบ {len(outcomes)-mh} งวด | {dates[0]} ถึง {dates[-1]}")
                progress.progress((idx+1)/max(1, len(selected)))
            if all_results:
                result_df = pd.concat(all_results, ignore_index=True)
                st.session_state["lottery_results"] = result_df
                st.session_state["lottery_audit"] = audit
            else:
                st.error("ไม่พบข้อมูลประเภทรางวัลที่เลือก กรุณาตรวจสอบค่า prize ใน CSV")
        if "lottery_results" in st.session_state:
            result_df = st.session_state["lottery_results"]
            st.subheader("ผลการทดสอบ")
            for line in st.session_state.get("lottery_audit", []): st.write("• " + line)
            view = result_df.copy()
            view["อัตราถูกอย่างน้อย 1 เลข"] = view["อัตราถูกอย่างน้อย 1 เลข"].map(fmt_pct)
            view["โอกาสสุ่มคาดหวัง"] = view["โอกาสสุ่มคาดหวัง"].map(fmt_pct)
            view["ส่วนต่างจากสุ่ม"] = result_df["ส่วนต่างจากสุ่ม"].map(lambda x: f"{x*100:+.2f} จุดเปอร์เซ็นต์")
            st.dataframe(view.drop(columns=["method_key"]), use_container_width=True, hide_index=True)
            st.subheader("เปรียบเทียบอัตราเข้า Top 10")
            chart_data = result_df[result_df["Top_K"] == 10].pivot(index="วิธี", columns="ประเภทรางวัล",
                                                                    values="อัตราถูกอย่างน้อย 1 เลข")
            st.bar_chart(chart_data)
            st.info("การเข้า = ในชุดเลข Top K มีเลขถูกรางวัลอย่างน้อย 1 เลข ไม่ได้หมายถึงทายเลขตรงทุกตัว และผลย้อนหลังไม่ยืนยันว่าจะทำนายอนาคตได้")
            csv_bytes = result_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button("⬇️ ดาวน์โหลดผล Backtest (CSV)", csv_bytes,
                               "backtest_summary.csv", "text/csv", use_container_width=True)
    except Exception as e:
        st.error(f"อ่านหรือประมวลผลไฟล์ไม่สำเร็จ: {e}")
else:
    st.info("เริ่มต้นโดยอัปโหลดไฟล์ CSV ผลหวยย้อนหลัง")
st.markdown("---")
st.caption("ข้อจำกัด: ทดสอบเฉพาะเลขท้าย 2 ตัว, เลขหน้า 3 ตัว และเลขท้าย 3 ตัวที่ระบุในข้อมูล ไม่รวมรางวัลอื่นเป็นผลเป้าหมาย")
