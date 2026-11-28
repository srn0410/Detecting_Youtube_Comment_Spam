import io
import json
import re
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = ROOT_DIR / "config.json"

MAX_COMMENT_CHARS = 1000
MAX_CSV_BYTES = 5 * 1024 * 1024
MAX_CSV_ROWS = 5000

URL_PATTERN = re.compile(
    r"(https?://\S+|www\.\S+|\b(?:bit\.ly|t\.me|wa\.me|tinyurl\.com|goo\.gl|youtu\.be|linktr\.ee)/\S+|\b[a-z0-9-]{2,}\.(?:com|in|org|net|io|ly|me|xyz|co|info|biz)(?:/\S*|\b))",
    re.IGNORECASE,
)
POS_EMOJIS = set("❤❤️♥🔥😍🥰😘👏👍🙌💯🎉🥳🤩😎😁😊😂🤣👌✨💖💕")
NEG_EMOJIS = set("😡🤬👎😭💔🤡🤢🤮😒😞😔🙄💩😤😠")


def load_json_config() -> Dict[str, Any]:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def clean_text(text: Any, clean_cfg: Optional[Dict[str, Any]] = None) -> str:
    """Clean YouTube comments for Spam classification (UT-01, UT-02)."""
    if not isinstance(text, str):
        return ""
    cfg = clean_cfg or {}
    s = text.strip()
    if not s:
        return ""
    if cfg.get("replace_urls", True):
        s = URL_PATTERN.sub(" URLTOKEN ", s)
    if cfg.get("remove_emojis", True) or cfg.get("strip_punctuation", True):
        keep_pattern = r"[^a-zA-Z0-9\s\u0900-\u097F]" if cfg.get("keep_hinglish", True) else r"[^a-zA-Z0-9\s]"
        if cfg.get("strip_punctuation", True):
            s = re.sub(keep_pattern, " ", s)
        else:
            s = re.sub("[\U00010000-\U0010ffff]", " ", s)
    if cfg.get("lowercase", True):
        s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    if cfg.get("replace_urls", True):
        s = re.sub(r"\burltoken\b", "<URL>", s, flags=re.IGNORECASE)
    return s


def clean_text_sentiment(text: Any, clean_cfg: Optional[Dict[str, Any]] = None) -> str:
    """Clean YouTube comments for Sentiment classification while keeping polarity emojis and negations."""
    if not isinstance(text, str):
        return ""
    cfg = clean_cfg or {}
    s = text.strip()
    if not s:
        return ""
    if cfg.get("replace_urls", True):
        s = URL_PATTERN.sub(" URLTOKEN ", s)
    if cfg.get("map_sentiment_emojis", True):
        chars = []
        for ch in s:
            if ch in POS_EMOJIS:
                chars.append(" emojipos ")
            elif ch in NEG_EMOJIS:
                chars.append(" emojineg ")
            else:
                chars.append(ch)
        s = "".join(chars)
    if cfg.get("expand_negations", True):
        s = re.sub(r"n['’]t\b", " not", s, flags=re.IGNORECASE)
    if cfg.get("strip_punctuation", True):
        keep_pattern = r"[^a-zA-Z0-9\s\u0900-\u097F]" if cfg.get("keep_hinglish", True) else r"[^a-zA-Z0-9\s]"
        s = re.sub(keep_pattern, " ", s)
    if cfg.get("lowercase", True):
        s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    if cfg.get("replace_urls", True):
        s = re.sub(r"\burltoken\b", "<URL>", s, flags=re.IGNORECASE)
    return s


def validate_comment(text: Any) -> Tuple[bool, str]:
    """Validate single comment input (1 to 1,000 non-whitespace characters, UT-03)."""
    if not isinstance(text, str) or not text.strip():
        return False, "Please enter a comment between 1 and 1,000 characters. (Enter 1 to 1,000 characters)"
    if len(text) > MAX_COMMENT_CHARS:
        return False, "Please enter a comment between 1 and 1,000 characters. (Enter 1 to 1,000 characters)"
    return True, ""


def read_csv_bytes(raw_bytes: bytes, filename: str = "upload.csv") -> Tuple[Optional[pd.DataFrame], str]:
    """Read uploaded CSV safely with size check and UTF-8 -> Latin-1 decoding."""
    if not filename.lower().endswith(".csv") or len(raw_bytes) > MAX_CSV_BYTES:
        return None, "Please upload a .csv file under 5 MB."
    if len(raw_bytes) == 0:
        return None, "Could not read CSV file."
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), encoding=enc)
            if df.empty or len(df.columns) == 0:
                return None, "Could not read CSV file."
            return df, ""
        except Exception:
            continue
    return None, "Could not read CSV file."


def validate_csv(df: pd.DataFrame, text_column: str = "content") -> Tuple[bool, str]:
    """Validate CSV DataFrame structure and row count (UT-04, LLD 2.5)."""
    if df is None or not isinstance(df, pd.DataFrame):
        return False, "Could not read CSV file."
    if text_column not in df.columns:
        return False, f"Required column '{text_column}' missing (Required column '{text_column}' is missing)."
    if len(df) > MAX_CSV_ROWS:
        return False, f"CSV exceeds the maximum limit of {MAX_CSV_ROWS:,} rows per upload."
    non_empty = df[text_column].dropna().astype(str).str.strip()
    if non_empty.eq("").all() or len(non_empty) == 0:
        return False, f"Selected column '{text_column}' contains only empty comments."
    return True, ""


def sanitize_csv_cell(val: Any) -> Any:
    """Prefix spreadsheet formula trigger characters (=, +, -, @) before export (UT-08)."""
    if isinstance(val, str):
        stripped = val.lstrip(" \t\r\n")
        if stripped.startswith(("=", "+", "-", "@")):
            return "'" + val
    return val


def export_csv(df: pd.DataFrame) -> bytes:
    """Return formula-safe UTF-8 CSV bytes for spreadsheet download (UT-08)."""
    safe_df = df.copy()
    for col in safe_df.columns:
        if safe_df[col].dtype == object:
            safe_df[col] = safe_df[col].map(sanitize_csv_cell)
    return safe_df.to_csv(index=False).encode("utf-8")


def _file_mtimes() -> Tuple[float, float, float, float, float]:
    cfg = load_json_config()
    files = [
        CONFIG_PATH,
        ROOT_DIR / cfg["paths"]["best_model_path"],
        ROOT_DIR / cfg["paths"]["best_model_meta_path"],
        ROOT_DIR / cfg["sentiment_paths"]["best_model_path"],
        ROOT_DIR / cfg["sentiment_paths"]["best_model_meta_path"],
    ]
    return tuple(p.stat().st_mtime if p.exists() else 0.0 for p in files)


def _load_bundle_uncached() -> Dict[str, Any]:
    cfg = load_json_config()
    spam_model_path = ROOT_DIR / cfg["paths"]["best_model_path"]
    spam_meta_path = ROOT_DIR / cfg["paths"]["best_model_meta_path"]
    sent_model_path = ROOT_DIR / cfg["sentiment_paths"]["best_model_path"]
    sent_meta_path = ROOT_DIR / cfg["sentiment_paths"]["best_model_meta_path"]
    spam_bench_path = ROOT_DIR / cfg["paths"]["benchmarks_csv"]
    sent_bench_path = ROOT_DIR / cfg["sentiment_paths"]["benchmarks_csv"]

    for req_p in (spam_model_path, spam_meta_path, sent_model_path, sent_meta_path):
        if not req_p.exists():
            raise FileNotFoundError(f"Required model artifact missing: {req_p}")

    return {
        "cfg": cfg,
        "spam_model": joblib.load(spam_model_path),
        "spam_meta": json.loads(spam_meta_path.read_text(encoding="utf-8")),
        "sent_model": joblib.load(sent_model_path),
        "sent_meta": json.loads(sent_meta_path.read_text(encoding="utf-8")),
        "spam_bench": pd.read_csv(spam_bench_path) if spam_bench_path.exists() else pd.DataFrame(),
        "sent_bench": pd.read_csv(sent_bench_path) if sent_bench_path.exists() else pd.DataFrame(),
    }


@st.cache_resource(show_spinner="Loading Spam & Sentiment models...")
def get_cached_resources(mtime_key: Tuple[float, float, float, float, float]) -> Dict[str, Any]:
    _ = mtime_key
    return _load_bundle_uncached()


def load_models() -> Dict[str, Any]:
    """Load models via Streamlit resource cache (auto-refreshes when files change)."""
    if is_running_in_streamlit():
        return get_cached_resources(_file_mtimes())
    return _load_bundle_uncached()


def predict_sentiment(
    text: Any,
    threshold: Optional[float] = None,
    resources: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Predict Positive / Negative sentiment for a single comment (UT-09)."""
    if not isinstance(text, str) or not text.strip():
        return {"sentiment_label": "Empty", "sentiment_score": None, "warning": "Empty input"}

    res = resources or load_models()
    sent_meta = res["sent_meta"]
    thr = float(sent_meta["optimal_sentiment_threshold"] if threshold is None else threshold)
    cleaned = clean_text_sentiment(text, res["cfg"].get("sentiment_text_cleaning")) or "emptycomment"
    pos_prob = float(res["sent_model"].predict_proba([cleaned])[0][1])
    label = "Positive" if pos_prob >= thr else "Negative"
    return {
        "sentiment_label": label,
        "sentiment_score": round(pos_prob, 4),
        "sentiment_cleaned": cleaned,
    }


def predict_one(
    text: Any,
    check_sent: bool = True,
    sentiment_override: bool = False,
    spam_threshold: Optional[float] = None,
    sent_threshold: Optional[float] = None,
    resources: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Two-stage prediction: Spam detection first, then conditional Sentiment analysis (UT-05, UT-06, UT-07)."""
    if not isinstance(text, str) or not text.strip():
        return {
            "comment_id": str(uuid.uuid4())[:8],
            "spam_label": "Invalid",
            "spam_score": None,
            "sentiment_label": "Skipped",
            "sentiment_score": None,
            "warning": "Empty input: Enter 1 to 1,000 characters.",
        }

    res = resources or load_models()
    spam_meta = res["spam_meta"]
    s_thr = float(spam_meta["optimal_spam_threshold"] if spam_threshold is None else spam_threshold)
    cleaned_spam = clean_text(text, res["cfg"].get("text_cleaning")) or "emptycomment"
    spam_prob = float(res["spam_model"].predict_proba([cleaned_spam])[0][1])
    spam_label = "Spam" if spam_prob >= s_thr else "Not Spam"

    sent_label = "Skipped"
    sent_score = None
    if check_sent and (spam_label == "Not Spam" or sentiment_override):
        s_res = predict_sentiment(text, threshold=sent_threshold, resources=res)
        sent_label = s_res["sentiment_label"]
        sent_score = s_res["sentiment_score"]
    elif spam_label == "Spam" and not sentiment_override:
        sent_label = "Skipped (Spam)"

    return {
        "comment_id": str(uuid.uuid4())[:8],
        "spam_label": spam_label,
        "spam_score": round(spam_prob, 4),
        "sentiment_label": sent_label,
        "sentiment_score": sent_score,
        "cleaned_spam": cleaned_spam,
    }


def predict_batch(
    df: pd.DataFrame,
    col: str = "content",
    check_sent: bool = True,
    sentiment_override: bool = False,
    spam_threshold: Optional[float] = None,
    sent_threshold: Optional[float] = None,
    resources: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, int]:
    """Batch predict Spam and conditional Sentiment across valid CSV rows (skipping blank or >1,000 char rows)."""
    res = resources or load_models()
    cfg = res["cfg"]
    s_thr = float(res["spam_meta"]["optimal_spam_threshold"] if spam_threshold is None else spam_threshold)
    se_thr = float(res["sent_meta"]["optimal_sentiment_threshold"] if sent_threshold is None else sent_threshold)

    raw_series = df[col].fillna("").astype(str)
    valid_mask = raw_series.str.strip().ne("") & (raw_series.str.len() <= MAX_COMMENT_CHARS)
    skipped_count = int((~valid_mask).sum())

    work = df.loc[valid_mask].copy().reset_index(drop=True)
    if work.empty:
        return pd.DataFrame(columns=["comment_id", "content", "spam_label", "spam_score", "sentiment_label", "sentiment_score"]), skipped_count

    texts = work[col].astype(str).tolist()
    cleaned_spam = [clean_text(t, cfg.get("text_cleaning")) or "emptycomment" for t in texts]
    spam_probs = res["spam_model"].predict_proba(cleaned_spam)[:, 1]
    spam_labels = ["Spam" if p >= s_thr else "Not Spam" for p in spam_probs]

    sent_labels = ["Skipped (Spam)" if lbl == "Spam" else "Skipped" for lbl in spam_labels]
    sent_scores: list = [None] * len(texts)

    run_sent_idx = [
        i for i, lbl in enumerate(spam_labels) if check_sent and (lbl == "Not Spam" or sentiment_override)
    ]
    if run_sent_idx:
        cleaned_sent = [clean_text_sentiment(texts[i], cfg.get("sentiment_text_cleaning")) or "emptycomment" for i in run_sent_idx]
        pos_probs = res["sent_model"].predict_proba(cleaned_sent)[:, 1]
        for j, orig_i in enumerate(run_sent_idx):
            prob = float(pos_probs[j])
            sent_labels[orig_i] = "Positive" if prob >= se_thr else "Negative"
            sent_scores[orig_i] = round(prob, 4)

    out_df = pd.DataFrame({
        "comment_id": work["comment_id"].astype(str) if "comment_id" in work.columns else [f"row_{i+1}" for i in range(len(work))],
        "content": texts,
        "spam_label": spam_labels,
        "spam_score": [round(float(p), 4) for p in spam_probs],
        "sentiment_label": sent_labels,
        "sentiment_score": sent_scores,
    })
    return out_df, skipped_count


def is_running_in_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return False


def render_app():
    st.set_page_config(
        page_title="YouTube Comment Spam & Sentiment Analyzer",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        .verdict-card {
            padding: 1rem 1.2rem;
            border-radius: 10px;
            border: 1px solid rgba(148, 163, 184, 0.35);
            background-color: var(--secondary-background-color, #1e293b);
            color: var(--text-color, inherit);
            margin-bottom: 0.75rem;
        }
        .verdict-card p, .verdict-card strong {
            color: var(--text-color, inherit);
        }
        .badge-spam { background: #fee2e2; color: #991b1b; padding: 0.25rem 0.65rem; border-radius: 999px; font-weight: 700; font-size: 0.9rem; display: inline-block; }
        .badge-ham { background: #dcfce7; color: #166534; padding: 0.25rem 0.65rem; border-radius: 999px; font-weight: 700; font-size: 0.9rem; display: inline-block; }
        .badge-pos { background: #dbeafe; color: #1e40af; padding: 0.25rem 0.65rem; border-radius: 999px; font-weight: 700; font-size: 0.9rem; display: inline-block; }
        .badge-neg { background: #ffedd5; color: #9a3412; padding: 0.25rem 0.65rem; border-radius: 999px; font-weight: 700; font-size: 0.9rem; display: inline-block; }
        .badge-skip { background: #e2e8f0; color: #334155; padding: 0.25rem 0.65rem; border-radius: 999px; font-weight: 700; font-size: 0.9rem; display: inline-block; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    try:
        res = load_models()
    except Exception as exc:
        st.error(f"Could not load trained models from models/: {exc}")
        st.stop()

    spam_meta = res["spam_meta"]
    sent_meta = res["sent_meta"]
    default_spam_thr = float(spam_meta["optimal_spam_threshold"])
    default_sent_thr = float(sent_meta["optimal_sentiment_threshold"])

    # Sidebar Navigation (LLD Slide 9 & Slide 10)
    with st.sidebar:
        st.title("🛡️ Spam & Sentiment")
        st.caption("Indian + Global YouTube Comment Analyzer (EN + Hinglish)")
        active_screen = st.radio(
            "Navigation",
            options=["Single Comment", "Batch CSV", "Model Scores"],
            index=0,
        )
        st.divider()
        st.markdown("**Active Pipeline**")
        st.caption(f"Spam: `{spam_meta['selected_version']}`")
        st.caption(f"Sentiment: `{sent_meta['selected_version']}`")

        with st.expander("Decision Thresholds", expanded=False):
            spam_thr = st.slider("Spam Cutoff", min_value=0.10, max_value=0.90, value=default_spam_thr, step=0.05)
            sent_thr = st.slider("Positive Cutoff", min_value=0.10, max_value=0.90, value=default_sent_thr, step=0.05)

        st.divider()
        st.caption("No login required • Recent checks stay only in this browser tab.")

    if "recent_checks" not in st.session_state:
        st.session_state["recent_checks"] = []
    if "single_comment_input" not in st.session_state:
        st.session_state["single_comment_input"] = ""

    # ------------------------------------------------------------------
    # SCREEN 1: Single Comment Check
    # ------------------------------------------------------------------
    if active_screen == "Single Comment":
        st.header("Screen 1: Single Comment Check")
        st.write("Detects **Spam / Not Spam** first, then runs **Positive / Negative Sentiment** on genuine comments (or all comments if override is enabled).")

        # Quick preset chips for instant demoing
        p_cols = st.columns(4)
        presets = [
            ("Hinglish Praise", "Bhai mast explanation op video, DSA clear ho gaya!"),
            ("Hinglish Complaint", "Ekdum bakwas aur time waste video hai, clickbait band karo"),
            ("Telegram Scam", "Subscribe my telegram channel t.me/fastcash99 and earn 5000 daily!"),
            ("Contrastive (+)", "Start thoda slow tha par bura bilkul nahi hai, kaafi helpful tutorial."),
        ]
        for col_ui, (btn_lbl, sample_txt) in zip(p_cols, presets):
            if col_ui.button(btn_lbl, width="stretch"):
                st.session_state["single_comment_input"] = sample_txt

        comment_text = st.text_area(
            "YouTube Comment (1 to 1,000 characters)",
            key="single_comment_input",
            max_chars=MAX_COMMENT_CHARS,
            height=110,
            placeholder="Paste an English or Hinglish YouTube comment here...",
        )
        st.caption(f"Characters: {len(comment_text)} / {MAX_COMMENT_CHARS}")

        opt1, opt2 = st.columns(2)
        check_sentiment = opt1.checkbox("Check Sentiment (Positive / Negative)", value=True)
        sentiment_override = opt2.checkbox("Check sentiment even if Spam", value=False, disabled=not check_sentiment)

        if st.button("Analyze Comment", type="primary"):
            ok, err_msg = validate_comment(comment_text)
            if not ok:
                st.warning(err_msg)
            else:
                out = predict_one(
                    comment_text,
                    check_sent=check_sentiment,
                    sentiment_override=sentiment_override,
                    spam_threshold=spam_thr,
                    sent_threshold=sent_thr,
                    resources=res,
                )
                c1, c2 = st.columns(2)
                with c1:
                    badge = "badge-spam" if out["spam_label"] == "Spam" else "badge-ham"
                    st.markdown(
                        f'<div class="verdict-card"><strong>Stage 1 — Spam Detection</strong><br><br>'
                        f'<span class="{badge}">{out["spam_label"].upper()}</span>'
                        f'<p style="margin-top:0.6rem;">Spam Probability: <strong>{out["spam_score"]*100:.2f}%</strong> (cutoff {spam_thr:.2f})</p></div>',
                        unsafe_allow_html=True,
                    )
                    st.progress(min(1.0, max(0.0, float(out["spam_score"]))))

                with c2:
                    s_lbl = out["sentiment_label"]
                    if s_lbl == "Positive":
                        s_badge = "badge-pos"
                    elif s_lbl == "Negative":
                        s_badge = "badge-neg"
                    else:
                        s_badge = "badge-skip"
                    score_txt = f"{out['sentiment_score']*100:.2f}% Positive" if out["sentiment_score"] is not None else "Not executed"
                    st.markdown(
                        f'<div class="verdict-card"><strong>Stage 2 — Sentiment Analysis</strong><br><br>'
                        f'<span class="{s_badge}">{s_lbl.upper()}</span>'
                        f'<p style="margin-top:0.6rem;">Score: <strong>{score_txt}</strong> (cutoff {sent_thr:.2f})</p></div>',
                        unsafe_allow_html=True,
                    )
                    if out["sentiment_score"] is not None:
                        st.progress(min(1.0, max(0.0, float(out["sentiment_score"]))))

                with st.expander("Preprocessed Text Preview"):
                    st.code(f"Spam Cleaner     : {out['cleaned_spam']}")
                    if out["sentiment_score"] is not None:
                        st.code(f"Sentiment Cleaner: {clean_text_sentiment(comment_text, res['cfg'].get('sentiment_text_cleaning'))}")

                st.session_state["recent_checks"].insert(0, {
                    "comment": comment_text[:100],
                    "spam_label": out["spam_label"],
                    "spam_score": out["spam_score"],
                    "sentiment_label": out["sentiment_label"],
                    "sentiment_score": out["sentiment_score"],
                })
                st.session_state["recent_checks"] = st.session_state["recent_checks"][:15]

        if st.session_state["recent_checks"]:
            st.divider()
            h_col, b_col = st.columns([4, 1])
            h_col.subheader("Recent Checks (Current Browser Tab)")
            if b_col.button("Clear History"):
                st.session_state["recent_checks"] = []
                st.rerun()
            st.dataframe(pd.DataFrame(st.session_state["recent_checks"]), width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # SCREEN 2: Batch CSV Upload
    # ------------------------------------------------------------------
    elif active_screen == "Batch CSV":
        st.header("Screen 2: Batch CSV Upload")
        st.write(f"Upload a `.csv` file up to **5 MB** and **{MAX_CSV_ROWS:,} rows** for fast batch Spam & Sentiment scoring.")

        uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            df_in, read_err = read_csv_bytes(raw_bytes, uploaded.name)
            if read_err:
                st.error(read_err)
            else:
                cols_list = list(df_in.columns)
                default_idx = cols_list.index("content") if "content" in cols_list else 0
                c_col, o1, o2 = st.columns([2, 1, 1])
                text_column = c_col.selectbox("Text Column", options=cols_list, index=default_idx)
                batch_sent = o1.checkbox("Check Sentiment", value=True)
                batch_override = o2.checkbox("Sentiment Override", value=False, disabled=not batch_sent)

                if "content" not in cols_list:
                    st.info(f"Note: Standard column `'content'` not found; using selected column `'{text_column}'`.")

                if st.button("Run Batch Analysis", type="primary"):
                    ok, val_err = validate_csv(df_in, text_column=text_column)
                    if not ok:
                        st.error(val_err)
                    else:
                        preds_df, skipped = predict_batch(
                            df_in,
                            col=text_column,
                            check_sent=batch_sent,
                            sentiment_override=batch_override,
                            spam_threshold=spam_thr,
                            sent_threshold=sent_thr,
                            resources=res,
                        )
                        st.session_state["last_batch"] = (preds_df, skipped)

        if "last_batch" in st.session_state:
            preds_df, skipped = st.session_state["last_batch"]
            if skipped > 0:
                st.warning(f"Skipped {skipped} row(s) that were blank or exceeded {MAX_COMMENT_CHARS:,} characters.")

            total_n = len(preds_df)
            spam_n = int((preds_df["spam_label"] == "Spam").sum())
            ham_n = total_n - spam_n
            pos_n = int((preds_df["sentiment_label"] == "Positive").sum())
            neg_n = int((preds_df["sentiment_label"] == "Negative").sum())

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Processed", f"{total_n:,}")
            k2.metric("Spam", f"{spam_n:,}", f"{(spam_n/max(1,total_n))*100:.1f}%")
            k3.metric("Not Spam", f"{ham_n:,}", f"{(ham_n/max(1,total_n))*100:.1f}%")
            k4.metric("Positive", f"{pos_n:,}")
            k5.metric("Negative", f"{neg_n:,}")

            ch1, ch2 = st.columns(2)
            with ch1:
                st.markdown("**Spam vs Not Spam Counts**")
                st.bar_chart(preds_df["spam_label"].value_counts())
            with ch2:
                st.markdown("**Sentiment Breakdown**")
                st.bar_chart(preds_df["sentiment_label"].value_counts())

            filt = st.selectbox("Filter Table", ["All", "Spam Only", "Not Spam Only", "Positive Only", "Negative Only"])
            view_df = preds_df
            if filt == "Spam Only":
                view_df = preds_df[preds_df["spam_label"] == "Spam"]
            elif filt == "Not Spam Only":
                view_df = preds_df[preds_df["spam_label"] == "Not Spam"]
            elif filt == "Positive Only":
                view_df = preds_df[preds_df["sentiment_label"] == "Positive"]
            elif filt == "Negative Only":
                view_df = preds_df[preds_df["sentiment_label"] == "Negative"]

            st.dataframe(view_df, width="stretch", hide_index=True)

            csv_bytes = export_csv(preds_df)
            st.download_button(
                label="Download Safe Predictions CSV",
                data=csv_bytes,
                file_name="predictions_output.csv",
                mime="text/csv",
            )

    # ------------------------------------------------------------------
    # SCREEN 3: Model Comparison & Bias Check
    # ------------------------------------------------------------------
    else:
        st.header("Screen 3: Model Comparison & Bias Check")
        dataset_filter = st.selectbox("View Benchmark Scope", options=["All", "Indian+Global", "UCI"], index=0)

        s_cv = spam_meta["cv_metrics_5fold_unseen_videos"]
        s_aud = spam_meta["error_and_fairness_audit"]
        se_cv = sent_meta["cv_metrics_5fold_unseen_videos"]
        se_aud = sent_meta["error_and_fairness_audit"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Spam Winner F1 (CV)", f"{s_cv['spam_f1_mean']:.4f}", f"Fold-0: {spam_meta['holdout_fold0_metrics']['spam_f1']:.4f}")
        m2.metric("Indian-Ham False Pos.", f"{s_aud['scraped_indian_ham_fpr']*100:.2f}%", f"Hinglish Acc: {s_aud['hinglish_accuracy']*100:.2f}%")
        m3.metric("Sentiment Winner F1 (CV)", f"{se_cv['macro_f1_mean']:.4f}", f"Hinglish: {se_aud['hinglish_accuracy']*100:.2f}%")
        m4.metric("Contrastive Negation Acc", f"{se_aud['contrastive_pos_accuracy']*100:.1f}%", f"Lat: {s_aud['latency_ms_per_1k_comments']:.1f} / {se_aud['latency_ms_per_1k_comments']:.1f} ms")

        spam_df = res["spam_bench"].copy()
        sent_df = res["sent_bench"].copy()

        if dataset_filter == "UCI":
            st.subheader("Why an Unbiased Indian + Global Dataset Was Required (UCI Bias Proof)")
            uci_proof = pd.DataFrame([
                {"Model -> Evaluation Split": "UCI-Only MNB -> 5th UCI Video (Youtube05)", "Accuracy": 0.8892, "Precision": 0.8634, "Recall": 0.9080, "Spam F1": 0.8852, "Ham FPR (%)": 12.76},
                {"Model -> Evaluation Split": "UCI-Only TF-IDF+LR -> 5th UCI Video (Youtube05)", "Accuracy": 0.9324, "Precision": 0.9934, "Recall": 0.8621, "Spam F1": 0.9231, "Ham FPR (%)": 0.51},
                {"Model -> Evaluation Split": "UCI-Only MNB -> Unseen Indian Videos (Fold 0)", "Accuracy": 0.6323, "Precision": 0.5307, "Recall": 0.9797, "Spam F1": 0.6885, "Ham FPR (%)": 61.38},
                {"Model -> Evaluation Split": "UCI-Only TF-IDF+LR -> Unseen Indian Videos (Fold 0)", "Accuracy": 0.7589, "Precision": 0.7051, "Recall": 0.7195, "Spam F1": 0.7122, "Ham FPR (%)": 21.32},
                {"Model -> Evaluation Split": "Unbiased Winner (SVC_v4) -> Unseen Indian Videos (Fold 0)", "Accuracy": 0.9964, "Precision": 0.9914, "Recall": 1.0000, "Spam F1": 0.9957, "Ham FPR (%)": 0.62},
                {"Model -> Evaluation Split": "Unbiased Winner (SVC_v4) -> UCI Youtube05", "Accuracy": 0.9676, "Precision": 0.9451, "Recall": 0.9885, "Spam F1": 0.9663, "Ham FPR (%)": 5.10},
            ])
            st.dataframe(uci_proof, width="stretch", hide_index=True)

            st.subheader("Why Bilingual ML Beats English-Only Sentiment Lexicons")
            lex_proof = pd.DataFrame([
                {"Model / Evaluation Scope": "English-Only Lexicon -> Fold-0 All Comments", "Accuracy": 0.6064, "Macro F1": 0.5363, "Neg Recall (%)": 22.44},
                {"Model / Evaluation Scope": "English-Only Lexicon -> Fold-0 Hinglish Only", "Accuracy": 0.3942, "Macro F1": 0.3697, "Neg Recall (%)": 14.24},
                {"Model / Evaluation Scope": "Selected Bilingual Winner (S_SVC_v5) -> Fold-0 All", "Accuracy": 0.9872, "Macro F1": 0.9872, "Neg Recall (%)": 97.85},
                {"Model / Evaluation Scope": "Selected Bilingual Winner (S_SVC_v5) -> Fold-0 Hinglish", "Accuracy": 0.9928, "Macro F1": 0.9916, "Neg Recall (%)": 98.96},
            ])
            st.dataframe(lex_proof, width="stretch", hide_index=True)

        elif dataset_filter == "Indian+Global":
            st.subheader("Indian Hinglish & Scraped Wild-Comment Audit (Spam Models — Top 15)")
            if not spam_df.empty:
                in_cols = ["model_family", "version", "cv_spam_f1_mean", "scraped_in_ham_fpr", "scraped_in_spam_recall", "hinglish_acc", "english_acc", "custom_suite_passes"]
                st.dataframe(spam_df[in_cols].sort_values("cv_spam_f1_mean", ascending=False).head(15).round(4), width="stretch", hide_index=True)

            st.subheader("Hinglish & Contrastive Negation Audit (Sentiment Models — Top 15)")
            if not sent_df.empty:
                se_cols = ["model_family", "version", "cv_macro_f1_mean", "hinglish_acc", "english_acc", "contrastive_pos_acc", "scraped_in_neg_recall", "custom_suite_passes"]
                st.dataframe(sent_df[se_cols].sort_values("cv_macro_f1_mean", ascending=False).head(15).round(4), width="stretch", hide_index=True)

        else:
            st.subheader(f"Phase 1: All {len(spam_df)} Spam Model Versions (5-Fold Unseen-Video CV)")
            if not spam_df.empty:
                sp_cols = ["model_family", "version", "cv_acc_mean", "cv_prec_mean", "cv_rec_mean", "cv_spam_f1_mean", "scraped_in_ham_fpr", "hinglish_acc", "custom_suite_passes", "latency_ms_per_1k"]
                st.dataframe(spam_df[sp_cols].sort_values("cv_spam_f1_mean", ascending=False).round(4), width="stretch", hide_index=True)

            st.subheader(f"Phase 2: All {len(sent_df)} Sentiment Model Versions (5-Fold Unseen-Video CV)")
            if not sent_df.empty:
                st_cols = ["model_family", "version", "cv_acc_mean", "cv_prec_mean", "cv_rec_mean", "cv_macro_f1_mean", "hinglish_acc", "contrastive_pos_acc", "custom_suite_passes", "latency_ms_per_1k"]
                st.dataframe(sent_df[st_cols].sort_values("cv_macro_f1_mean", ascending=False).round(4), width="stretch", hide_index=True)

        st.divider()
        p1_col, p2_col = st.columns(2)
        spam_chart = ROOT_DIR / "models" / "model_comparison_proof.png"
        sent_chart = ROOT_DIR / "models" / "sentiment_comparison_proof.png"
        if spam_chart.exists():
            p1_col.image(str(spam_chart), caption="Phase 1: Spam Model Multi-Dimensional Proof", width="stretch")
        if sent_chart.exists():
            p2_col.image(str(sent_chart), caption="Phase 2: Sentiment Model Multi-Dimensional Proof", width="stretch")


if is_running_in_streamlit():
    render_app()
