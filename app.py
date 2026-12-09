import io
import itertools
import numpy as np
import pandas as pd
import streamlit as st
from collections import Counter

st.set_page_config(page_title="Thai Lottery Analyzer", page_icon="🎯", layout="wide")
st.title("ระบบวิเคราะห์ผลสลากกินแบ่งรัฐบาล")
st.caption("วิเคราะห์ย้อนหลังเฉพาะรางวัลที่ 1 และเลขท้าย 2 ตัว ด้วย Walk-forward Backtest")

st.info(
    "เครื่องมือนี้ใช้ศึกษาสถิติย้อนหลัง ไม่สามารถทำนายหรือรับประกันผลสลากงวดถัดไปได้ "
    "การออกรางวัลเป็นการสุ่ม และผลย้อนหลังไม่ทำให้เลขใดมีโอกาสถูกรางวัลมากขึ้น"
)

@st.cache_data
def load_draws(file_bytes):
    df = pd.read_csv(io.BytesIO(file_bytes), dtype=str)
    required = {"date", "first", "back2"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError("ไม่พบคอลัมน์ที่จำเป็น: " + ", ".join(sorted(missing)))
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["first"] = df["first"].fillna("").str.strip().str.replace(r"\.0$", "", regex=True)
    df["back2"] = df["back2"].fillna("").str.strip().str.replace(r"\.0$", "", regex=True)
    df["first"] = df["first"].str.replace(r"\D", "", regex=True).str.zfill(6)
    df["back2"] = df["back2"].str.replace(r"\D", "", regex=True).str.zfill(2)
    df = df.dropna(subset=["date"])
    df = df[(df["first"].str.fullmatch(r"\\d{6}")) & (df["back2"].str.fullmatch(r"\\d{2}"))]
    df = df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    return df

def rank_two(history, method, window):
    vals = history["back2"].tolist()
    n = len(vals)
    freq = Counter(vals)
    recent = Counter(vals[-window:])
    overdue = {x: n - 1 - max((i for i, v in enumerate(vals) if v == x), default=-1) for x in (f"{i:02d}" for i in range(100))}
    scores = {}
    for x in (f"{i:02d}" for i in range(100)):
        if method == "ความถี่สะสม":
            score = freq[x]
        elif method == "ความถี่ช่วงล่าสุด":
            score = recent[x]
        elif method == "เลขที่ห่างหาย":
            score = overdue[x]
        else:  # ผสมความถี่ล่าสุดกับความถี่สะสม
            score = 0.6 * recent[x] / max(1, min(window, n)) + 0.4 * freq[x] / n
        scores[x] = score
    return sorted(scores, key=lambda x: (-scores[x], x))

def rank_first(history, method, window, top_k):
    vals = history["first"].tolist()
    n = len(vals)
    recent_vals = vals[-window:]
    # Estimate digit probabilities independently by position, with Laplace smoothing.
    counts_all = np.ones((6, 10), dtype=float)
    counts_recent = np.ones((6, 10), dtype=float)
    for value in vals:
        for pos, ch in enumerate(value):
            counts_all[pos, int(ch)] += 1
    for value in recent_vals:
        for pos, ch in enumerate(value):
            counts_recent[pos, int(ch)] += 1
    p_all = counts_all / counts_all.sum(axis=1, keepdims=True)
    p_recent = counts_recent / counts_recent.sum(axis=1, keepdims=True)
    if method == "ความถี่สะสมรายหลัก":
        probs = p_all
    elif method == "ความถี่ช่วงล่าสุดรายหลัก":
        probs = p_recent
    else:
        probs = 0.6 * p_recent + 0.4 * p_all
        probs = probs / probs.sum(axis=1, keepdims=True)

    # Beam search finds high-scoring 6-digit combinations without enumerating 1,000,000 values.
    beam = [("", 0.0)]
    beam_width = max(1000, top_k * 100)
    for pos in range(6):
        candidates = []
        for prefix, score in beam:
            for digit in range(10):
                candidates.append((prefix + str(digit), score + np.log(probs[pos, digit])))
        candidates.sort(key=lambda item: (-item[1], item[0]))
        beam = candidates[:beam_width]
    # Avoid returning previously observed exact first-prize numbers where possible.
    seen = set(vals)
    ranked = [x for x, _ in beam if x not in seen]
    if len(ranked) < top_k:
        ranked.extend([x for x, _ in beam if x not in ranked])
    return ranked[:top_k]

def evaluate(df, target, method, min_history, window, top_k, simulations, seed):
    rng = np.random.default_rng(seed)
    actual_col = "first" if target == "รางวัลที่ 1" else "back2"
    results = []
    for idx in range(min_history, len(df)):
        history = df.iloc[:idx]
        actual = df.iloc[idx][actual_col]
        if target == "รางวัลที่ 1":
            picks = rank_first(history, method, window, top_k)
            random_picks = rng.choice([f"{i:06d}" for i in range(1_000_000)], size=top_k, replace=False)
        else:
            picks = rank_two(history, method, window)[:top_k]
            random_picks = rng.choice([f"{i:02d}" for i in range(100)], size=min(top_k, 100), replace=False)
        results.append({
            "date": df.iloc[idx]["date"].date().isoformat(),
            "actual": actual,
            "hit": actual in picks,
            "random_hit": actual in random_picks,
            "prediction_count": len(picks)
        })
    return pd.DataFrame(results)

uploaded = st.file_uploader("อัปโหลดไฟล์ draws.csv", type=["csv"])
if uploaded:
    try:
        df = load_draws(uploaded.getvalue())
        if df.empty:
            st.error("ไม่พบแถวข้อมูลที่มี date, first และ back2 ถูกต้อง")
            st.stop()
        st.success(f"อ่านข้อมูลได้ {len(df):,} งวด ตั้งแต่ {df.date.min().date()} ถึง {df.date.max().date()}")
        st.dataframe(df[["date", "first", "back2"]].tail(10), use_container_width=True)
        st.download_button("ดาวน์โหลดข้อมูลที่ระบบอ่านได้", df.to_csv(index=False).encode("utf-8-sig"),
                           "draws_cleaned.csv", "text/csv")

        c1, c2 = st.columns(2)
        with c1:
            target = st.selectbox("ประเภทรางวัลที่ต้องการทดสอบ", ["เลขท้าย 2 ตัว", "รางวัลที่ 1"])
            min_default = min(100, max(20, len(df)//2))
            min_history = st.number_input("จำนวนงวดเริ่มต้นก่อนเริ่มทดสอบ", min_value=10,
                                          max_value=max(10, len(df)-1), value=min(min_default, max(10, len(df)-1)))
            top_k = st.number_input("จำนวนเลขที่เลือกต่อหนึ่งงวด (Top-K)", min_value=1,
                                    max_value=100 if target == "เลขท้าย 2 ตัว" else 1000, value=10)
        with c2:
            window = st.selectbox("ช่วงข้อมูลล่าสุด", [20, 50, 100], index=1)
            methods = (["ความถี่สะสม", "ความถี่ช่วงล่าสุด", "เลขที่ห่างหาย", "ผสมความถี่ล่าสุดกับความถี่สะสม"]
                       if target == "เลขท้าย 2 ตัว" else
                       ["ความถี่สะสมรายหลัก", "ความถี่ช่วงล่าสุดรายหลัก", "ผสมความถี่รายหลัก"])
            method = st.selectbox("วิธีจัดอันดับเลข", methods)
            seed = st.number_input("Random seed", min_value=0, value=42)
        if st.button("เริ่ม Walk-forward Backtest", type="primary"):
            if min_history >= len(df):
                st.error("จำนวนงวดเริ่มต้นต้องน้อยกว่าจำนวนงวดทั้งหมด")
            else:
                with st.spinner("กำลังทดสอบย้อนหลัง..."):
                    res = evaluate(df, target, method, int(min_history), int(window), int(top_k), 1000, int(seed))
                if res.empty:
                    st.warning("มีข้อมูลไม่เพียงพอสำหรับการทดสอบ")
                else:
                    hits = int(res.hit.sum())
                    random_hits = int(res.random_hit.sum())
                    total = len(res)
                    st.subheader("ผลการทดสอบ")
                    a, b, c = st.columns(3)
                    a.metric("งวดที่ทดสอบ", f"{total:,}")
                    b.metric("วิธีที่เลือก: ถูกรางวัลใน Top-K", f"{hits:,} ({hits/total:.2%})")
                    c.metric("สุ่ม: ถูกรางวัลใน Top-K", f"{random_hits:,} ({random_hits/total:.2%})")
                    st.caption("ผลสุ่มในตารางเป็นการสุ่มหนึ่งชุดต่อหนึ่งงวดเพื่อเทียบอัตรา Top-K; ไม่ใช่การรับรองความได้เปรียบทางสถิติ")
                    st.dataframe(res, use_container_width=True)
                    st.download_button("ดาวน์โหลดผล Backtest CSV", res.to_csv(index=False).encode("utf-8-sig"),
                                       "walk_forward_results.csv", "text/csv")
    except Exception as e:
        st.error(f"อ่านไฟล์ไม่สำเร็จ: {e}")
else:
    st.markdown("""
    **รูปแบบไฟล์ที่รองรับ:** `draws.csv` จากชุดข้อมูลของคุณ โดยต้องมีคอลัมน์ `date`, `first`, `back2`

    ตัวอย่าง:
    ```csv
    date,first,back2
    2010-03-01,215227,97
    2010-03-16,364222,97
    ```
    ระบบจะเก็บเลขเป็นข้อความเพื่อรักษาเลขศูนย์นำหน้า เช่น `07` และ `000123`
    """)
