"""
수학 문제은행 입력 앱 (Streamlit + SQLite + 무료 OCR)

실행:  streamlit run app.py
"""
import datetime as dt
import io
import json
import shutil
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

# ───────────────────────── 설정 ─────────────────────────
DB_PATH = Path("problems.db")
IMG_DIR = Path("images")
BACKUP_DIR = Path("backups")
IMG_DIR.mkdir(exist_ok=True)
BACKUP_DIR.mkdir(exist_ok=True)

# Windows에서 Tesseract 경로를 못 찾을 때 직접 지정 (예시)
TESSERACT_CMD = None  # r"C:\Program Files\Tesseract-OCR\tesseract.exe"

UNITS = [
    "다항식", "방정식과 부등식", "도형의 방정식", "집합과 명제", "함수",
    "수열", "지수와 로그", "삼각함수", "극한", "미분", "적분",
    "확률과 통계", "기하", "기타",
]
TYPES = ["객관식", "단답형", "서술형"]
STATUS = ["초안", "검수완료"]
CIRCLED = ["①", "②", "③", "④", "⑤"]

st.set_page_config(page_title="문제은행", layout="wide")


# ───────────────────────── DB ─────────────────────────
def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS problems (
            id          TEXT PRIMARY KEY,
            subject     TEXT DEFAULT '수학',
            unit        TEXT,
            concept     TEXT,
            difficulty  INTEGER CHECK (difficulty BETWEEN 1 AND 5),
            type        TEXT,
            body        TEXT NOT NULL,
            choices     TEXT,          -- JSON 리스트 (객관식만)
            answer      TEXT NOT NULL,
            solution    TEXT,
            points      INTEGER,
            source      TEXT,
            image_path  TEXT,
            status      TEXT DEFAULT '초안',
            last_used   DATE,
            created_at  TEXT,
            updated_at  TEXT
        )
        """
    )
    conn.commit()
    conn.close()


def next_id(conn):
    row = conn.execute(
        "SELECT MAX(CAST(SUBSTR(id, 3) AS INTEGER)) AS n FROM problems"
    ).fetchone()
    return f"M-{(row['n'] or 0) + 1:04d}"


def backup_db():
    if DB_PATH.exists():
        shutil.copy(DB_PATH, BACKUP_DIR / f"problems_{dt.date.today():%Y%m%d}.db")


def notify(kind, text):
    st.session_state["msg"] = (kind, text)


# ───────────────────────── OCR ─────────────────────────
def is_pdf():
    f = st.session_state.get("ocr_file")
    return f is not None and f.name.lower().endswith(".pdf")


def load_source_image():
    f = st.session_state.get("ocr_file")
    if f is None:
        return None
    data = f.getvalue()
    if is_pdf():
        if fitz is None:
            st.warning("PDF를 쓰려면 pymupdf 설치가 필요해요: pip install pymupdf")
            return None
        doc = fitz.open(stream=data, filetype="pdf")
        page_no = min(int(st.session_state.get("ocr_page", 1)), len(doc))
        pix = doc[page_no - 1].get_pixmap(dpi=200)
        return Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
    return Image.open(io.BytesIO(data)).convert("RGB")


def get_crop():
    img = load_source_image()
    if img is None:
        return None
    x0, x1 = st.session_state.get("crop_x", (0, 100))
    y0, y1 = st.session_state.get("crop_y", (0, 100))
    w, h = img.size
    box = (int(w * x0 / 100), int(h * y0 / 100), int(w * x1 / 100), int(h * y1 / 100))
    if box[2] - box[0] < 5 or box[3] - box[1] < 5:
        return img
    return img.crop(box)


@st.cache_resource(show_spinner="EasyOCR 모델 불러오는 중...")
def get_easyocr():
    import easyocr
    return easyocr.Reader(["ko", "en"], gpu=False)


@st.cache_resource(show_spinner="pix2tex 모델 불러오는 중 (처음엔 다운로드로 오래 걸려요)...")
def get_latex_model():
    from pix2tex.cli import LatexOCR
    return LatexOCR()


def ocr_text(img, engine):
    if engine == "Tesseract":
        import pytesseract
        if TESSERACT_CMD:
            pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
        return pytesseract.image_to_string(img, lang="kor+eng").strip()
    import numpy as np
    reader = get_easyocr()
    return "\n".join(reader.readtext(np.array(img), detail=0, paragraph=True)).strip()


def append_body(text):
    cur = st.session_state.get("body", "").strip()
    st.session_state["body"] = f"{cur}\n{text}".strip() if cur else text


def do_text_ocr():
    try:
        img = get_crop()
        text = ocr_text(img, st.session_state.get("ocr_engine", "Tesseract"))
        if text:
            append_body(text)
            notify("success", "본문 OCR 완료. 내용을 검수해 주세요.")
        else:
            notify("error", "인식된 글자가 없어요. 영역을 다시 지정해 보세요.")
    except Exception as e:
        notify("error", f"본문 OCR 실패: {e}")


def do_formula_ocr():
    try:
        img = get_crop()
        latex = get_latex_model()(img)
        st.session_state["formula"] = latex
        notify("success", "수식 변환 완료. 아래에서 확인/수정 후 본문에 삽입하세요.")
    except Exception as e:
        notify("error", f"수식 OCR 실패 (pix2tex 설치 확인): {e}")


def do_pdf_text():
    try:
        f = st.session_state["ocr_file"]
        doc = fitz.open(stream=f.getvalue(), filetype="pdf")
        page_no = min(int(st.session_state.get("ocr_page", 1)), len(doc))
        text = doc[page_no - 1].get_text().strip()
        if text:
            append_body(text)
            notify("success", "PDF 텍스트를 가져왔어요. (수식은 깨질 수 있어요)")
        else:
            notify("error", "텍스트 레이어가 없는 PDF예요. 본문 OCR을 사용하세요.")
    except Exception as e:
        notify("error", f"PDF 텍스트 추출 실패: {e}")


def insert_formula(display):
    latex = st.session_state.get("formula", "").strip()
    if not latex:
        return
    wrapped = f"$${latex}$$" if display else f"${latex}$"
    st.session_state["body"] = (st.session_state.get("body", "") + " " + wrapped).strip()


# ───────────────────────── 저장 / 수정 / 삭제 ─────────────────────────
def save_problem():
    s = st.session_state
    body = s.get("body", "").strip()
    answer = s.get("answer", "").strip()
    ptype = s["f_type"]

    if not body:
        return notify("error", "본문이 비어 있어요.")
    if not answer:
        return notify("error", "정답을 입력해 주세요.")

    choices = []
    if ptype == "객관식":
        choices = [s.get(f"c{i}", "").strip() for i in range(1, 6)]
        if not all(choices):
            return notify("error", "객관식은 보기 ①~⑤를 모두 채워 주세요.")

    conn = get_conn()
    try:
        dup = conn.execute("SELECT id FROM problems WHERE body = ?", (body,)).fetchone()
        if dup:
            return notify("error", f"같은 본문의 문제가 이미 있어요: {dup['id']}")

        pid = next_id(conn)
        img_path = ""
        fig = s.get(f"figure_{s['fk']}")
        if fig is not None:
            ext = Path(fig.name).suffix.lower() or ".png"
            p = IMG_DIR / f"{pid}{ext}"
            p.write_bytes(fig.getvalue())
            img_path = str(p)

        now = dt.datetime.now().isoformat(timespec="seconds")
        conn.execute(
            """
            INSERT INTO problems
              (id, subject, unit, concept, difficulty, type, body, choices, answer,
               solution, points, source, image_path, status, created_at, updated_at)
            VALUES (?, '수학', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pid, s["f_unit"], s.get("f_concept", "").strip(), s["f_diff"], ptype,
                body, json.dumps(choices, ensure_ascii=False), answer,
                s.get("solution", "").strip(), s["points"], s.get("source", "").strip(),
                img_path, s["f_status"], now, now,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    backup_db()

    # 다음 문제 입력을 위해 초기화 (단원/난이도/유형/출처는 유지)
    s["body"] = ""
    s["answer"] = ""
    s["solution"] = ""
    s["f_concept"] = ""
    s["formula"] = ""
    for i in range(1, 6):
        s[f"c{i}"] = ""
    s["fk"] += 1
    notify("success", f"{pid} 저장 완료!")


def update_problem(pid):
    s = st.session_state
    choices = [c.strip() for c in s[f"e_choices_{pid}"].splitlines() if c.strip()]
    conn = get_conn()
    conn.execute(
        """
        UPDATE problems SET unit=?, concept=?, difficulty=?, type=?, body=?, choices=?,
               answer=?, solution=?, points=?, source=?, status=?, updated_at=?
        WHERE id=?
        """,
        (
            s[f"e_unit_{pid}"], s[f"e_concept_{pid}"], s[f"e_diff_{pid}"], s[f"e_type_{pid}"],
            s[f"e_body_{pid}"], json.dumps(choices, ensure_ascii=False), s[f"e_answer_{pid}"],
            s[f"e_solution_{pid}"], s[f"e_points_{pid}"], s[f"e_source_{pid}"],
            s[f"e_status_{pid}"], dt.datetime.now().isoformat(timespec="seconds"), pid,
        ),
    )
    conn.commit()
    conn.close()
    backup_db()
    notify("success", f"{pid} 수정 완료")


def delete_problem(pid):
    if not st.session_state.get(f"confirm_del_{pid}"):
        return notify("error", "삭제하려면 확인 체크박스를 먼저 선택하세요.")
    conn = get_conn()
    conn.execute("DELETE FROM problems WHERE id = ?", (pid,))
    conn.commit()
    conn.close()
    notify("success", f"{pid} 삭제 완료")


# ───────────────────────── 화면 ─────────────────────────
init_db()
s = st.session_state
s.setdefault("fk", 0)
s.setdefault("body", "")
s.setdefault("answer", "")
s.setdefault("solution", "")
s.setdefault("f_concept", "")
s.setdefault("formula", "")
s.setdefault("f_diff", 3)
s.setdefault("points", 3)
s.setdefault("source", "")
for _i in range(1, 6):
    s.setdefault(f"c{_i}", "")

st.title("📐 수학 문제은행")

if "msg" in s:
    kind, text = s.pop("msg")
    (st.success if kind == "success" else st.error)(text)

tab_add, tab_list = st.tabs(["➕ 문제 추가", "📚 문제 목록 / 수정"])

# ── 탭 1: 문제 추가 ──
with tab_add:
    with st.expander("📷 OCR로 채우기 (이미지 / PDF)"):
        st.file_uploader(
            "문제 이미지 또는 PDF", type=["png", "jpg", "jpeg", "pdf"], key="ocr_file"
        )
        if s.get("ocr_file") is not None:
            if is_pdf():
                st.number_input("PDF 페이지", min_value=1, max_value=999, value=1, key="ocr_page")
            crop = get_crop()
            if crop is not None:
                left, right = st.columns(2)
                with left:
                    st.slider("가로 범위 (%)", 0, 100, (0, 100), key="crop_x")
                    st.slider("세로 범위 (%)", 0, 100, (0, 100), key="crop_y")
                    st.selectbox("본문 OCR 엔진", ["Tesseract", "EasyOCR"], key="ocr_engine")
                with right:
                    st.image(crop, caption="선택된 영역 (이 부분이 OCR 됩니다)")

                b1, b2, b3 = st.columns(3)
                b1.button("🔤 본문 OCR → 본문에 추가", on_click=do_text_ocr)
                b2.button("➗ 수식 OCR (이 영역 = 수식 하나)", on_click=do_formula_ocr)
                if is_pdf():
                    b3.button("📄 PDF 텍스트 직접 추출", on_click=do_pdf_text)

        st.text_input("수식 LaTeX (OCR 결과 / 직접 수정 가능)", key="formula")
        if s["formula"].strip():
            st.latex(s["formula"])
            f1, f2, _ = st.columns([1, 1, 3])
            f1.button("본문에 $…$ 삽입", on_click=insert_formula, args=(False,))
            f2.button("본문에 $$…$$ 삽입", on_click=insert_formula, args=(True,))

    form_col, preview_col = st.columns(2)

    with form_col:
        r1 = st.columns(3)
        r1[0].selectbox("단원", UNITS, key="f_unit")
        r1[1].selectbox("유형", TYPES, key="f_type")
        r1[2].slider("난이도", 1, 5, key="f_diff")
        st.text_input("세부개념", key="f_concept", placeholder="예: 이차함수의 최대·최소")
        st.text_area(
            "본문 (수식은 $...$ 로 감싸기)", key="body", height=200,
            placeholder=r"예: 이차함수 $f(x)=x^2-4x+3$ 의 최솟값은?",
        )
        if s["f_type"] == "객관식":
            for i in range(1, 6):
                st.text_input(f"보기 {CIRCLED[i - 1]}", key=f"c{i}")
        st.text_input("정답", key="answer")
        st.text_area("해설", key="solution", height=120)
        r2 = st.columns(3)
        r2[0].number_input("배점", 1, 100, key="points")
        r2[1].text_input("출처", key="source", placeholder="예: 2025 6월 모평 12번")
        r2[2].selectbox("검수상태", STATUS, key="f_status")
        st.file_uploader(
            "도형/그래프 이미지 (선택)", type=["png", "jpg", "jpeg"], key=f"figure_{s['fk']}"
        )
        st.button("💾 저장", type="primary", on_click=save_problem)

    with preview_col:
        st.subheader("미리보기")
        st.markdown(s["body"] or "_본문을 입력하면 여기에 표시돼요._")
        if s["f_type"] == "객관식":
            for i in range(1, 6):
                if s.get(f"c{i}"):
                    st.markdown(f"{CIRCLED[i - 1]} {s[f'c{i}']}")
        fig = s.get(f"figure_{s['fk']}")
        if fig is not None:
            st.image(fig)
        if s["answer"]:
            st.markdown(f"**정답:** {s['answer']}")
        if s["solution"]:
            st.markdown("**해설**")
            st.markdown(s["solution"])

# ── 탭 2: 목록 / 수정 ──
with tab_list:
    fc = st.columns(4)
    f_units = fc[0].multiselect("단원", UNITS)
    f_diff = fc[1].slider("난이도 범위", 1, 5, (1, 5))
    f_status = fc[2].multiselect("검수상태", STATUS)
    f_kw = fc[3].text_input("본문 검색")

    sql = (
        "SELECT id, unit, concept, difficulty, type, status, last_used, "
        "SUBSTR(body, 1, 40) AS body FROM problems WHERE difficulty BETWEEN ? AND ?"
    )
    params = [f_diff[0], f_diff[1]]
    if f_units:
        sql += f" AND unit IN ({','.join('?' * len(f_units))})"
        params += f_units
    if f_status:
        sql += f" AND status IN ({','.join('?' * len(f_status))})"
        params += f_status
    if f_kw:
        sql += " AND body LIKE ?"
        params.append(f"%{f_kw}%")
    sql += " ORDER BY id DESC"

    conn = get_conn()
    df = pd.read_sql_query(sql, conn, params=params)
    all_df = pd.read_sql_query("SELECT * FROM problems ORDER BY id", conn)
    conn.close()

    st.caption(f"{len(df)}개 (전체 {len(all_df)}개)")
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button(
        "전체 CSV 내보내기",
        all_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="problems.csv",
        mime="text/csv",
    )

    st.divider()
    if len(df):
        pid = st.selectbox("수정/삭제할 문제", df["id"].tolist())
        conn = get_conn()
        row = conn.execute("SELECT * FROM problems WHERE id = ?", (pid,)).fetchone()
        conn.close()
        if row:
            ec, ep = st.columns(2)
            with ec:
                r = st.columns(3)
                r[0].selectbox(
                    "단원", UNITS, key=f"e_unit_{pid}",
                    index=UNITS.index(row["unit"]) if row["unit"] in UNITS else 0,
                )
                r[1].selectbox("유형", TYPES, key=f"e_type_{pid}", index=TYPES.index(row["type"]))
                r[2].slider("난이도", 1, 5, row["difficulty"], key=f"e_diff_{pid}")
                st.text_input("세부개념", row["concept"] or "", key=f"e_concept_{pid}")
                st.text_area("본문", row["body"], height=180, key=f"e_body_{pid}")
                st.text_area(
                    "보기 (한 줄에 하나)",
                    "\n".join(json.loads(row["choices"] or "[]")),
                    key=f"e_choices_{pid}",
                )
                st.text_input("정답", row["answer"], key=f"e_answer_{pid}")
                st.text_area("해설", row["solution"] or "", height=100, key=f"e_solution_{pid}")
                r = st.columns(3)
                r[0].number_input("배점", 1, 100, row["points"] or 3, key=f"e_points_{pid}")
                r[1].text_input("출처", row["source"] or "", key=f"e_source_{pid}")
                r[2].selectbox(
                    "검수상태", STATUS, key=f"e_status_{pid}",
                    index=STATUS.index(row["status"]) if row["status"] in STATUS else 0,
                )
                b = st.columns([1, 1, 2])
                b[0].button("수정 저장", type="primary", on_click=update_problem, args=(pid,))
                b[2].checkbox("삭제 확인", key=f"confirm_del_{pid}")
                b[1].button("🗑 삭제", on_click=delete_problem, args=(pid,))
            with ep:
                st.subheader("미리보기")
                st.markdown(s[f"e_body_{pid}"])
                for i, c in enumerate(
                    [c for c in s[f"e_choices_{pid}"].splitlines() if c.strip()]
                ):
                    st.markdown(f"{CIRCLED[i]} {c}")
                if row["image_path"] and Path(row["image_path"]).exists():
                    st.image(row["image_path"])
                st.markdown(f"**정답:** {s[f'e_answer_{pid}']}")