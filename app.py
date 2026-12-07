"""
수학 문제은행 입력 앱 (Streamlit + SQLite + 무료 OCR)

실행:  streamlit run app.py
"""
import base64
import datetime as dt
import hashlib
import html
import io
import json
import random
import re
import shutil
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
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
# 보기 배치 (문제마다 선택): 자동 = 보기 길이에 따라 5열/3열/1열을 알아서 고름
CHOICE_LAYOUTS = {"auto": "자동", "c5": "가로 한 줄 (5열)", "c3": "3열", "c1": "세로 (1열)"}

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
            title       TEXT,
            unit        TEXT,
            concept     TEXT,
            difficulty  INTEGER CHECK (difficulty BETWEEN 1 AND 5),
            type        TEXT,
            body        TEXT NOT NULL,
            choices     TEXT,          -- JSON 리스트 (객관식만)
            choice_layout TEXT,        -- 보기 배치: auto / c5 / c3 / c1
            answer      TEXT NOT NULL,
            solution    TEXT,
            points      INTEGER,
            source      TEXT,
            tags        TEXT,          -- 쉼표로 구분 (예: 기출,킬러)
            image_path  TEXT,
            status      TEXT DEFAULT '초안',
            last_used   DATE,
            created_at  TEXT,
            updated_at  TEXT
        )
        """
    )
    # 예전 DB(제목 컬럼 없음) 자동 업그레이드
    cols = [r[1] for r in conn.execute("PRAGMA table_info(problems)")]
    for col in ("title", "tags", "choice_layout"):
        if col not in cols:
            conn.execute(f"ALTER TABLE problems ADD COLUMN {col} TEXT")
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


def parse_tags(text):
    """'기출, 킬러 #6월모평' → ['기출', '킬러', '6월모평']"""
    return list(dict.fromkeys(t for t in re.split(r"[,\s#]+", text or "") if t))


def fmt_tags(text):
    return ",".join(parse_tags(text))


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
              (id, subject, title, unit, concept, difficulty, type, body, choices, choice_layout, answer,
               solution, points, source, tags, image_path, status, created_at, updated_at)
            VALUES (?, '수학', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pid, s.get("f_title", "").strip(), s["f_unit"], s.get("f_concept", "").strip(),
                s["f_diff"], ptype,
                body, json.dumps(choices, ensure_ascii=False), s.get("f_clayout", "auto"), answer,
                s.get("solution", "").strip(), s["points"], s.get("source", "").strip(),
                fmt_tags(s.get("f_tags", "")),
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
    s["f_title"] = ""
    s["f_clayout"] = "auto"
    s["f_concept"] = ""
    s["formula"] = ""
    for i in range(1, 6):
        s[f"c{i}"] = ""
    s["fk"] += 1
    notify("success", f"{pid} 저장 완료!")


def update_problem(pid):
    s = st.session_state
    choices = [c.strip() for c in s[f"e_choices_{pid}"].splitlines() if c.strip()]
    fk = s.get(f"e_fk_{pid}", 0)
    conn = get_conn()
    try:
        old = conn.execute("SELECT image_path FROM problems WHERE id = ?", (pid,)).fetchone()
        img_path = (old["image_path"] if old else "") or ""

        new_fig = s.get(f"e_fig_{pid}_{fk}")
        if new_fig is not None:  # 새 이미지로 교체/추가
            ext = Path(new_fig.name).suffix.lower() or ".png"
            new_path = IMG_DIR / f"{pid}{ext}"
            new_path.write_bytes(new_fig.getvalue())
            if img_path and Path(img_path) != new_path:
                Path(img_path).unlink(missing_ok=True)
            img_path = str(new_path)
        elif s.get(f"e_delimg_{pid}") and img_path:  # 이미지 삭제
            Path(img_path).unlink(missing_ok=True)
            img_path = ""

        conn.execute(
            """
            UPDATE problems SET title=?, unit=?, concept=?, difficulty=?, type=?, body=?,
                   choices=?, choice_layout=?, answer=?, solution=?, points=?, source=?, tags=?, status=?,
                   image_path=?, updated_at=?
            WHERE id=?
            """,
            (
                s[f"e_title_{pid}"].strip(), s[f"e_unit_{pid}"], s[f"e_concept_{pid}"],
                s[f"e_diff_{pid}"], s[f"e_type_{pid}"], s[f"e_body_{pid}"],
                json.dumps(choices, ensure_ascii=False), s.get(f"e_clayout_{pid}", "auto"), s[f"e_answer_{pid}"],
                s[f"e_solution_{pid}"], s[f"e_points_{pid}"], s[f"e_source_{pid}"],
                fmt_tags(s[f"e_tags_{pid}"]), s[f"e_status_{pid}"], img_path,
                dt.datetime.now().isoformat(timespec="seconds"), pid,
            ),
        )
        conn.commit()
    finally:
        conn.close()
    backup_db()
    s[f"e_fk_{pid}"] = fk + 1          # 업로더 초기화
    s[f"e_delimg_{pid}"] = False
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
s.setdefault("f_title", "")
s.setdefault("f_clayout", "auto")
s.setdefault("f_concept", "")
s.setdefault("formula", "")
s.setdefault("f_diff", 3)
s.setdefault("points", 3)
s.setdefault("source", "")
s.setdefault("f_tags", "")
for _i in range(1, 6):
    s.setdefault(f"c{_i}", "")

st.title("📐 수학 문제은행")

# 메시지 자리를 항상 같은 위치에 확보 (탭 위 요소 개수가 바뀌면 탭이 첫 화면으로 초기화되는 문제 방지)
msg_slot = st.empty()
if "msg" in s:
    kind, text = s.pop("msg")
    (msg_slot.success if kind == "success" else msg_slot.error)(text)

tab_add, tab_list, tab_exam = st.tabs(["➕ 문제 추가", "📚 문제 목록 / 수정", "📝 시험지 만들기"])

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
        st.text_input(
            "문제 제목 (선택)", key="f_title",
            placeholder="예: 이차함수 최솟값 기본  (목록 관리용, 시험지에는 인쇄되지 않아요)",
        )
        r1 = st.columns(3)
        r1[0].selectbox("단원", UNITS, key="f_unit")
        r1[1].selectbox("유형", TYPES, key="f_type")
        r1[2].slider("난이도", 1, 5, key="f_diff")
        st.text_input("세부개념", key="f_concept", placeholder="예: 이차함수의 최대·최소")
        st.text_area(
            "본문 (수식은 $...$ 로 감싸기)", key="body", height=200,
            help="[조건] ... [/조건] 으로 감싸면 시험지에서 (가)(나) 조건 박스로 출력돼요.",
            placeholder=r"예: 이차함수 $f(x)=x^2-4x+3$ 의 최솟값은?",
        )
        if s["f_type"] == "객관식":
            for i in range(1, 6):
                st.text_input(f"보기 {CIRCLED[i - 1]}", key=f"c{i}")
            st.selectbox(
                "보기 배치 (이 문제만)", list(CHOICE_LAYOUTS),
                format_func=CHOICE_LAYOUTS.get, key="f_clayout",
                help="시험지에서 보기를 어떻게 늘어놓을지. 자동이면 보기 길이에 따라 정해져요.",
            )
        st.text_input("정답", key="answer")
        st.text_area("해설", key="solution", height=120)
        r2 = st.columns(3)
        r2[0].number_input("배점", 1, 100, key="points")
        r2[1].text_input("출처", key="source", placeholder="예: 2025 6월 모평 12번")
        r2[2].selectbox("검수상태", STATUS, key="f_status")
        st.text_input(
            "태그", key="f_tags",
            placeholder="예: 기출, 킬러, 6월모평  (쉼표·띄어쓰기로 구분 / 검색·출제 필터에 사용)",
        )
        st.file_uploader(
            "도형/그래프 이미지 (선택)", type=["png", "jpg", "jpeg"], key=f"figure_{s['fk']}"
        )
        st.button("💾 저장", type="primary", on_click=save_problem)

    with preview_col:
        st.subheader("미리보기")
        if s.get("f_title"):
            st.caption(f"제목: {s['f_title']}")
        if parse_tags(s.get("f_tags")):
            st.caption("태그: " + ", ".join(parse_tags(s["f_tags"])))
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
    f_kw = fc[3].text_input("검색 (제목·본문·출처·태그·개념)")

    conn = get_conn()
    tag_opts = sorted({t for (x,) in conn.execute("SELECT tags FROM problems") for t in parse_tags(x)})
    conn.close()
    fc2 = st.columns([1, 2, 1])
    f_src = fc2[0].text_input("출처 포함")
    f_tags = fc2[1].multiselect("태그", tag_opts)
    f_tag_all = fc2[2].checkbox("태그 모두 포함", True)

    sql = (
        "SELECT id, title, unit, concept, difficulty, type, status, source, tags, last_used, "
        "SUBSTR(body, 1, 40) AS body FROM problems WHERE difficulty BETWEEN ? AND ?"
    )
    params = [f_diff[0], f_diff[1]]
    if f_units:
        sql += f" AND unit IN ({','.join('?' * len(f_units))})"
        params += f_units
    if f_status:
        sql += f" AND status IN ({','.join('?' * len(f_status))})"
        params += f_status
    for tok in f_kw.split():  # 띄어쓰기로 나눈 단어를 모두 포함 (AND)
        sql += " AND (body LIKE ? OR title LIKE ? OR concept LIKE ? OR source LIKE ? OR tags LIKE ?)"
        params += [f"%{tok}%"] * 5
    if f_src.strip():
        sql += " AND source LIKE ?"
        params.append(f"%{f_src.strip()}%")
    sql += " ORDER BY id DESC"

    conn = get_conn()
    df = pd.read_sql_query(sql, conn, params=params)
    all_df = pd.read_sql_query("SELECT * FROM problems ORDER BY id", conn)
    conn.close()
    if f_tags:
        want = set(f_tags)
        df = df[
            df["tags"].apply(
                lambda t: want <= set(parse_tags(t)) if f_tag_all else bool(want & set(parse_tags(t)))
            )
        ]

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
        names = {
            r.id: (r.title if isinstance(r.title, str) and r.title
                   else r.body.replace("\n", " ")[:30])
            for r in df.itertuples()
        }
        pid = st.selectbox(
            "수정/삭제할 문제", df["id"].tolist(),
            format_func=lambda i: f"{i} · {names.get(i, '')}",
        )
        conn = get_conn()
        row = conn.execute("SELECT * FROM problems WHERE id = ?", (pid,)).fetchone()
        conn.close()
        if row:
            ec, ep = st.columns(2)
            with ec:
                st.text_input("문제 제목", row["title"] or "", key=f"e_title_{pid}")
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
                cl = row["choice_layout"] if row["choice_layout"] in CHOICE_LAYOUTS else "auto"
                st.selectbox(
                    "보기 배치 (이 문제만)", list(CHOICE_LAYOUTS),
                    index=list(CHOICE_LAYOUTS).index(cl),
                    format_func=CHOICE_LAYOUTS.get, key=f"e_clayout_{pid}",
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
                st.text_input("태그", row["tags"] or "", key=f"e_tags_{pid}")
                s.setdefault(f"e_fk_{pid}", 0)
                st.file_uploader(
                    "이미지 교체/추가 (png, jpg)", type=["png", "jpg", "jpeg"],
                    key=f"e_fig_{pid}_{s[f'e_fk_{pid}']}",
                )
                if row["image_path"] and Path(row["image_path"]).exists():
                    st.checkbox("현재 이미지 삭제 (새 이미지를 올리면 교체가 우선)", key=f"e_delimg_{pid}")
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
                new_fig = s.get(f"e_fig_{pid}_{s[f'e_fk_{pid}']}")
                has_old = bool(row["image_path"]) and Path(row["image_path"]).exists()
                if new_fig is not None:
                    st.image(new_fig, caption="교체 예정 이미지 (수정 저장 시 반영)")
                elif has_old and s.get(f"e_delimg_{pid}"):
                    st.caption("🗑 수정 저장하면 이미지가 삭제돼요.")
                elif has_old:
                    st.image(row["image_path"])
                st.markdown(f"**정답:** {s[f'e_answer_{pid}']}")


# ═════════════════════════ 시험지 생성기 (HTML → 인쇄 / PDF 저장) ═════════════════════════
TYPE_ORDER = {"객관식": 0, "단답형": 1, "서술형": 2}
SEC_LABEL = {"객관식": "5지선다형", "단답형": "단답형", "서술형": "서술형"}
PAPER = {"A4": (210, 297), "B4": (257, 364)}


def fetch_problems(ids):
    """id 순서를 유지한 채 문제 전체 행을 dict 리스트로 가져옴."""
    if not ids:
        return []
    conn = get_conn()
    rows = conn.execute(
        f"SELECT * FROM problems WHERE id IN ({','.join('?' * len(ids))})", list(ids)
    ).fetchall()
    conn.close()
    by_id = {r["id"]: dict(r) for r in rows}
    return [by_id[i] for i in ids if i in by_id]


_MATH_RE = re.compile(
    r"\$\$.*?\$\$|\$[^$]+?\$|\\\(.*?\\\)|\\\[.*?\\\]"
    r"|\\begin\{(aligned|align\*?|gathered?)\}.*?\\end\{\1\}",
    re.S,
)


def _newlines(t):
    """수식 바깥의 줄바꿈만 <br>로. (수식 안의 줄바꿈은 공백으로 — <br>가 끼면 KaTeX가 수식을 못 찾음)"""
    out, pos = [], 0
    for m in _MATH_RE.finditer(t):
        out.append(t[pos:m.start()].replace("\n", "<br>"))
        out.append(re.sub(r"\s*\n\s*", " ", m.group(0)))
        pos = m.end()
    out.append(t[pos:].replace("\n", "<br>"))
    return "".join(out)


def fmt_text(text):
    """HTML 이스케이프 + 줄바꿈 + [조건]...[/조건] 박스. ($...$ 수식은 KaTeX가 처리)"""
    t = html.escape((text or "").strip(), quote=False)
    t = re.sub(
        r"\s*\[조건\](.*?)\[/조건\]\s*",
        lambda m: f'<div class="cond">{m.group(1).strip()}</div>',
        t,
        flags=re.S,
    )
    return _newlines(t)


def img_tag(path):
    """이미지를 base64로 내장 → 다운로드한 HTML 한 파일만으로 완결."""
    if not path:
        return ""
    p = Path(path)
    if not p.exists():
        return ""
    mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}.get(
        p.suffix.lower(), "image/png"
    )
    b64 = base64.b64encode(p.read_bytes()).decode()
    return f'<div class="fig"><img src="data:{mime};base64,{b64}"></div>'


def choices_html(choices, layout="auto"):
    """보기 배치. layout이 auto면 길이에 따라 5열 / 3열 / 1열 자동 (수능 스타일)."""
    if not choices:
        return ""
    plain = [re.sub(r"\\[a-zA-Z]+|[{}$^_\\]", "", c) for c in choices]
    longest = max(len(x) for x in plain)
    cls = "c5" if longest <= 10 else ("c3" if longest <= 24 else "c1")
    if layout in ("c5", "c3", "c1"):
        cls = layout
    items = "".join(
        f'<div class="ch"><span class="cn">{CIRCLED[i]}</span>{fmt_text(c)}</div>'
        for i, c in enumerate(choices[:5])
    )
    return f'<div class="choices {cls}">{items}</div>'


def build_units(problems, cfg):
    units = []
    prev_type = None
    for n, p in enumerate(problems, 1):
        sec = ""
        if p["type"] != prev_type:
            label = SEC_LABEL.get(p["type"], p["type"])
            sec = f'<div class="sec"><span>{label}</span></div>'
            prev_type = p["type"]

        body = fmt_text(p["body"])
        if cfg["show_points"] and p.get("points"):
            body += f' <span class="pt">[{p["points"]}점]</span>'

        choices = json.loads(p.get("choices") or "[]")
        extra = ""
        if cfg["answer_mode"]:
            extra = f'<div class="ans"><b>정답</b> {fmt_text(p["answer"])}</div>'
            if p.get("solution"):
                extra += f'<div class="sol"><b>해설</b><br>{fmt_text(p["solution"])}</div>'

        units.append(
            f'<div class="unit" data-sec="{1 if sec else 0}" data-no="{n}">{sec}'
            f'<div class="prob"><div class="no">{n}.</div><div class="content">'
            f'<div class="body">{body}</div>{img_tag(p.get("image_path"))}'
            f"{choices_html(choices, p.get('choice_layout'))}{extra}</div></div></div>"
        )

    if cfg["answer_mode"]:
        cells = "".join(
            f'<span class="ac"><b>{n}</b>&nbsp;{fmt_text(p["answer"])}</span>'
            for n, p in enumerate(problems, 1)
        )
        units.insert(
            0,
            '<div class="unit" data-sec="1" data-no="0"><div class="sec"><span>정답표</span></div>'
            f'<div class="atable">{cells}</div></div>',
        )
    return units


def info_html(cfg):
    parts = []
    if cfg["show_name"]:
        parts.append('<span>이름 <span class="line" style="width:34mm"></span></span>')
    if cfg["show_date"]:
        parts.append('<span>날짜 <span class="line" style="width:26mm"></span></span>')
    parts.append(f'<span>시험 시간 <b>{cfg["minutes"]}분</b></span>')
    if cfg["show_total"]:
        parts.append(f'<span>총점 <b>{cfg["total"]}점</b></span>')
    if cfg["show_score"]:
        parts.append(
            f'<span>점수 <span class="line" style="width:14mm"></span> / {cfg["total"]}</span>'
        )
    return '<div class="info sans">' + "".join(parts) + "</div>"


def head1_html(cfg):
    e = html.escape
    period = e(cfg["period"])
    shown = f'<span class="period sans">{period}</span>' if period else ""
    ghost = f'<span class="period sans ghost">{period}</span>' if period else ""
    return (
        f'<div class="h1-top sans"><div class="h1-title">{e(cfg["title"])}</div>'
        f'<div class="h1-num">1</div></div>'
        f'<div class="h1-main">{shown}<span class="subject sans">{e(cfg["subject"])}</span>{ghost}</div>'
        f'{info_html(cfg)}<div class="rule"></div>'
    )


EXAM_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8">
<title>%%TITLE%%</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/contrib/auto-render.min.js"></script>
<style>
@page { size: %%W%%mm %%H%%mm; margin: 0; }
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body { font-family: "Batang","바탕","KoPubWorldBatang","AppleMyungjo","Noto Serif KR",serif;
       font-size: %%FONT%%pt; line-height: 1.6; color: #000; background: #777; }
.sans { font-family: "Malgun Gothic","맑은 고딕","Apple SD Gothic Neo","Noto Sans KR",sans-serif; }

.bar { position: sticky; top: 0; z-index: 10; background: #222; color: #fff; padding: 6px 12px;
       font-size: 13px; line-height: 1.4; display: flex; gap: 10px; align-items: center; }
.bar button { padding: 4px 10px; cursor: pointer; }

.page { width: %%W%%mm; height: %%H%%mm; margin: 10px auto; background: #fff;
        padding: 10mm 12mm 6mm; display: flex; flex-direction: column;
        overflow: hidden; box-shadow: 0 0 6px rgba(0,0,0,.5); }
@media print {
  body { background: #fff; }
  .bar { display: none; }
  .page { margin: 0; box-shadow: none; break-after: page; page-break-after: always; }
  .page:last-child { break-after: auto; page-break-after: auto; }
}

/* 머리글 */
.h1-top { position: relative; text-align: center; font-size: 1.1em; }
.h1-num { position: absolute; right: 0; top: -2mm; font-size: 2.6em; line-height: 1; }
.h1-main { display: flex; align-items: center; gap: 8mm; margin-top: 4mm; }
.period { border: .35mm solid #000; border-radius: 6mm; padding: 1mm 4mm; font-size: 1.15em; white-space: nowrap; }
.period.ghost { visibility: hidden; }
.subject { flex: 1; text-align: center; font-size: 2.5em; font-weight: bold; line-height: 1.2; }
.info { display: flex; flex-wrap: wrap; gap: 2mm 8mm; align-items: flex-end; margin-top: 3mm; font-size: .95em; }
.line { display: inline-block; border-bottom: .3mm solid #000; height: 1em; vertical-align: bottom; }
.rule { border-top: .7mm solid #000; margin-top: 2.5mm; }
.hn { display: grid; grid-template-columns: 1fr auto 1fr; align-items: end; }
.hn .c { font-size: 1.6em; font-weight: bold; }
.hn .l, .hn .r { font-size: 2.2em; line-height: 1; }
.hn .r { text-align: right; }

/* 본문 2단 */
.cols { flex: 1; display: flex; min-height: 0; margin-top: 3mm; }
.col { flex: 1; min-width: 0; overflow: hidden; padding-right: 4.5mm; }
.col + .col { padding-right: 0; padding-left: 4.5mm; border-left: .3mm solid #000; }
.col.fixed { display: flex; flex-direction: column; }
.col.fixed .unit { padding-bottom: 0; }

.unit { padding-bottom: %%GAP%%mm; }
.sec { margin: 0 0 4mm; }
.sec span { display: inline-block; border: .3mm solid #000; padding: .8mm 9mm; font-size: 1.05em;
            font-family: "Malgun Gothic","맑은 고딕","Apple SD Gothic Neo","Noto Sans KR",sans-serif; }
.prob { display: grid; grid-template-columns: 1.9em 1fr; }
.no { font-weight: bold; }
.content { min-width: 0; }
.pt { white-space: nowrap; }
.cond { border: .3mm solid #000; padding: 2mm 3mm; margin: 2mm 0; }
.fig { text-align: center; margin: 2mm 0; }
.fig img { max-width: 100%; max-height: 70mm; }
.choices { display: grid; gap: 1mm 2mm; margin-top: 2.5mm; }
.c5 { grid-template-columns: repeat(5, auto); justify-content: space-between; }
.c3 { grid-template-columns: repeat(3, auto); justify-content: space-between; }
.c1 { grid-template-columns: 1fr; }
.cn { margin-right: .3em; }
.ans { margin-top: 2mm; }
.sol { margin-top: 1mm; font-size: .95em; }
.atable { display: grid; grid-template-columns: repeat(5, 1fr); gap: 1mm 2mm; }

/* 바닥글: 쪽번호 상자 */
.foot { height: 9mm; display: flex; justify-content: center; align-items: flex-end; }
.pbox { position: relative; width: 16mm; height: 7mm; border: .3mm solid #000; font-size: 8pt; line-height: 1; }
.pbox::after { content: ""; position: absolute; left: 50%; top: 50%; width: 17.5mm;
               border-top: .3mm solid #000; transform: translate(-50%, -50%) rotate(-23.6deg); }
.pn { position: absolute; left: 1.5mm; top: .6mm; }
.pt2 { position: absolute; right: 1.5mm; bottom: .6mm; }
</style></head>
<body>
<div class="bar sans">
  <button onclick="window.print()">🖨 인쇄 / PDF로 저장</button>
  <button onclick="location.reload()">↻ 다시 배치</button>
  <span id="warn">배치 중...</span>
</div>
<template id="head1">%%HEAD1%%</template>
<div id="source">%%UNITS%%</div>
<div id="pages"></div>
<script>
(function () {
  const CFG = %%CFG%%;
  const root = document.getElementById('pages');
  const pages = [];
  let colIdx = 0;
  const esc = s => s.replace(/[&<>]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;'}[c]));

  function headN(n) {
    return '<div class="hn sans"><div class="l">' + (n % 2 === 0 ? n : '') + '</div><div class="c">'
      + esc(CFG.subject) + '</div><div class="r">' + (n % 2 === 1 ? n : '') + '</div></div><div class="rule"></div>';
  }
  function makePage() {
    const n = pages.length + 1;
    const el = document.createElement('div');
    el.className = 'page';
    el.innerHTML = (n === 1 ? document.getElementById('head1').innerHTML : headN(n))
      + '<div class="cols"><div class="col"></div><div class="col"></div></div>'
      + '<div class="foot"><div class="pbox sans"><span class="pn">' + n + '</span><span class="pt2">0</span></div></div>';
    root.appendChild(el);
    pages.push(el);
    return el;
  }
  const curCol = () => pages[pages.length - 1].querySelectorAll('.col')[colIdx];
  function nextCol() { if (colIdx === 0) { colIdx = 1; } else { makePage(); colIdx = 0; } }

  const fixedMode = CFG.layout === 'fixed' && !CFG.answer;
  const overflows = c => c.scrollHeight > c.clientHeight + 1;

  // 사진이 칸보다 크면 비율을 유지한 채 줄여서 잘리지 않게 맞춤
  function shrinkImages(u, c) {
    const imgs = Array.from(u.querySelectorAll('.fig img'));
    if (!imgs.length) return;
    for (let i = 0; i < 40 && overflows(c); i++) {
      let shrunk = false;
      imgs.forEach(im => {
        const h = im.getBoundingClientRect().height;
        if (h > 60) { im.style.maxHeight = (h * 0.92) + 'px'; shrunk = true; }
      });
      if (!shrunk) break;
    }
  }

  function resetUnit(u) {
    u.style.flex = '';
    u.style.paddingBottom = '';
    u.querySelectorAll('.fig img').forEach(im => { im.style.maxHeight = ''; });
  }

  function place(units) {
    makePage(); colIdx = 0;
    if (fixedMode) {
      let count = 0;
      units.forEach(u => {
        if (u.dataset.sec === '1' && count > 0) { nextCol(); count = 0; }
        if (count >= CFG.perCol) { nextCol(); count = 0; }
        let c = curCol();
        c.classList.add('fixed');
        u.style.flex = '0 1 ' + (100 / CFG.perCol) + '%';
        c.appendChild(u); count++;
        // 내용이 슬롯보다 커서 칸을 넘으면 → 이 문제를 다음 칸으로 (잘리는 것보다 낫다)
        if (overflows(c) && c.children.length > 1) {
          c.removeChild(u); nextCol(); c = curCol();
          c.classList.add('fixed'); c.appendChild(u); count = 1;
        }
        if (overflows(c)) shrinkImages(u, c);
      });
    } else {
      units.forEach(u => {
        let c = curCol();
        u.style.paddingBottom = '0';           // 칸 끝에서는 풀이 여백이 없어도 되므로 내용만 먼저 검사
        c.appendChild(u);
        if (overflows(c) && c.children.length > 1) {
          c.removeChild(u); nextCol(); c = curCol(); c.appendChild(u);
        }
        if (overflows(c)) shrinkImages(u, c);
        u.style.paddingBottom = '';            // 뒤에 문제가 이어지면 여백 유지
      });
      document.querySelectorAll('.col').forEach(c => {
        if (c.lastElementChild) c.lastElementChild.style.paddingBottom = '0';
      });
    }
  }

  function layout(units) {
    root.innerHTML = ''; pages.length = 0; colIdx = 0;
    units.forEach(resetUnit);
    place(units);

    const total = pages.length;
    document.querySelectorAll('.pt2').forEach(e => { e.textContent = total; });

    const bad = [];
    pages.forEach((p, i) => p.querySelectorAll('.col').forEach(c => {
      if (overflows(c)) bad.push((i + 1) + '쪽');
    }));
    document.getElementById('warn').textContent = bad.length
      ? '⚠ 한 문제가 칸보다 길어 잘릴 수 있는 곳: ' + Array.from(new Set(bad)).join(', ') + ' (글자 크기·사진 크기를 줄여 보세요)'
      : '✔ 총 ' + total + '쪽';
  }

  let allUnits = [];
  function firstLayout() {
    const src = document.getElementById('source');
    allUnits = Array.from(src.children);
    layout(allUnits);
    src.remove();
    // 수식 글꼴이 뒤늦게 로드되며 높이가 달라질 수 있어 한 번 더 배치
    setTimeout(() => layout(allUnits), 1500);
  }

  function run() {
    try {
      if (typeof renderMathInElement === 'function') {
        renderMathInElement(document.getElementById('source'), {
          delimiters: [
            {left: '$$', right: '$$', display: true},
            {left: '$', right: '$', display: false},
            {left: '\\(', right: '\\)', display: false},
            {left: '\\[', right: '\\]', display: true},
            {left: '\\begin{aligned}', right: '\\end{aligned}', display: true},
            {left: '\\begin{align}', right: '\\end{align}', display: true},
            {left: '\\begin{align*}', right: '\\end{align*}', display: true},
            {left: '\\begin{gathered}', right: '\\end{gathered}', display: true},
            {left: '\\begin{gather}', right: '\\end{gather}', display: true}
          ],
          throwOnError: false
        });
      } else {
        console.warn('KaTeX를 불러오지 못했어요 (인터넷 연결 확인). 수식이 원문 그대로 보입니다.');
      }
    } catch (e) { console.warn(e); }
    const imgs = Array.from(document.querySelectorAll('#source img'));
    Promise.all(imgs.map(im => im.complete ? Promise.resolve()
        : new Promise(r => { im.onload = im.onerror = r; })))
      .then(() => (document.fonts ? document.fonts.ready : null))
      .then(() => setTimeout(firstLayout, 400));
  }
  window.addEventListener('load', run);
})();
</script>
</body></html>
"""


def build_exam_html(problems, cfg):
    w, h = PAPER[cfg["paper"]]
    js_cfg = json.dumps(
        {
            "subject": cfg["subject"],
            "layout": cfg["layout"],
            "perCol": cfg["per_col"],
            "answer": cfg["answer_mode"],
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")
    repl = {
        "W": str(w),
        "H": str(h),
        "FONT": str(cfg["font_pt"]),
        "GAP": str(cfg["gap_mm"]),
        "TITLE": html.escape(cfg["title"]),
        "HEAD1": head1_html(cfg),
        "UNITS": "".join(build_units(problems, cfg)),
        "CFG": js_cfg,
    }
    return re.sub(r"%%(\w+)%%", lambda m: repl.get(m.group(1), m.group(0)), EXAM_TEMPLATE)


# ═════════════════════════ 탭 3: 시험지 만들기 ═════════════════════════
def autofill(ids, n):
    s = st.session_state
    k = min(int(n), len(ids))
    s["x_sel"] = random.sample(ids, k) if k else []
    s["x_ver"] = s.get("x_ver", 0) + 1


def pick_ids(ids, mode):
    """보이는 문제 전체 선택/해제, 선택 모두 해제."""
    s = st.session_state
    cur = s.get("x_sel", [])
    if mode == "add":
        s["x_sel"] = cur + [i for i in ids if i not in cur]
    elif mode == "remove":
        gone = set(ids)
        s["x_sel"] = [i for i in cur if i not in gone]
    else:
        s["x_sel"] = []
    s["x_ver"] = s.get("x_ver", 0) + 1


def record_used(ids):
    conn = get_conn()
    conn.executemany(
        "UPDATE problems SET last_used = ? WHERE id = ?",
        [(dt.date.today().isoformat(), i) for i in ids],
    )
    conn.commit()
    conn.close()
    notify("success", f"{len(ids)}문제의 출제일을 오늘로 기록했어요.")


def render_exam_tab():
    s = st.session_state
    s.setdefault("x_sel", [])

    conn = get_conn()
    pool = pd.read_sql_query(
        "SELECT id, title, unit, concept, difficulty, type, points, status, source, tags, "
        "last_used, body "
        "FROM problems ORDER BY id",
        conn,
    )
    conn.close()
    if pool.empty:
        st.info("먼저 '문제 추가' 탭에서 문제를 입력해 주세요.")
        return
    pool = pool.fillna({"title": "", "concept": "", "source": "", "tags": "", "last_used": ""})
    pool["points"] = pool["points"].fillna(0).astype(int)

    # ① 시험 정보
    st.subheader("① 시험 정보")
    c = st.columns(3)
    title = c[0].text_input("시험 제목", "2026학년도 모의고사 문제지", key="x_title")
    subject = c[1].text_input("영역/과목명", "수학 영역", key="x_subject")
    period = c[2].text_input("교시·회차 표시 (비워도 됨)", "제 2 교시", key="x_period")
    c = st.columns(4)
    minutes = c[0].number_input("시험 시간 (분)", 1, 300, 100, key="x_minutes")
    show_name = c[1].checkbox("이름 칸", True, key="x_name")
    show_date = c[2].checkbox("날짜 칸", False, key="x_date")
    show_score = c[3].checkbox("점수 칸", True, key="x_score")
    c = st.columns(4)
    show_total = c[0].checkbox("총점 표시", True, key="x_total")
    show_points = c[1].checkbox("문항 배점 [n점] 표시", True, key="x_pts")
    paper = c[2].selectbox("용지", list(PAPER), key="x_paper")
    font_pt = c[3].slider("글자 크기 (pt)", 8.0, 13.0, 10.0, 0.5, key="x_font")
    c = st.columns(2)
    layout_label = c[0].radio(
        "배치 방식",
        ["칸 고정 (열당 N문제, 수능 스타일)", "자동 흐름 (문제 아래 풀이 여백)"],
        key="x_layout",
    )
    fixed = layout_label.startswith("칸 고정")
    if fixed:
        per_col = c[1].slider("열당 문제 수", 1, 5, 2, key="x_percol")
        gap_mm = 0
    else:
        gap_mm = c[1].slider("문제 아래 풀이 여백 (mm)", 0, 120, 30, key="x_gap")
        per_col = 2

    # ② 문제 고르기
    st.subheader("② 문제 고르기")
    s.setdefault("x_ver", 0)
    all_ids = set(pool["id"])
    s["x_sel"] = [i for i in s["x_sel"] if i in all_ids]

    tag_opts = sorted({t for x in pool["tags"] for t in parse_tags(x)})
    r1 = st.columns(3)
    kw = r1[0].text_input("검색 (제목·본문·출처·태그·개념 / 띄어쓰기=AND)", key="x_kw")
    src_kw = r1[1].text_input("출처 포함", key="x_src")
    tags_sel = r1[2].multiselect("태그", tag_opts, key="x_tags")
    r2 = st.columns(4)
    units_sel = r2[0].multiselect("단원", UNITS, key="x_f_units")
    types_sel = r2[1].multiselect("유형", TYPES, key="x_f_types")
    diff_rng = r2[2].slider("난이도", 1, 5, (1, 5), key="x_f_diff")
    excl_days = r2[3].number_input("최근 N일 내 출제 제외", 0, 365, 0, key="x_f_excl")
    r3 = st.columns([1, 1, 3])
    only_ok = r3[0].checkbox("검수완료만", False, key="x_f_ok")
    tag_all = r3[1].checkbox("태그 모두 포함", True, key="x_tag_all")

    view = pool[pool["difficulty"].between(diff_rng[0], diff_rng[1])]
    if units_sel:
        view = view[view["unit"].isin(units_sel)]
    if types_sel:
        view = view[view["type"].isin(types_sel)]
    if only_ok:
        view = view[view["status"] == "검수완료"]
    if excl_days > 0:
        cutoff = (dt.date.today() - dt.timedelta(days=int(excl_days))).isoformat()
        view = view[view["last_used"] < cutoff]  # 출제 이력 없음("")도 포함
    if src_kw.strip():
        view = view[view["source"].str.contains(src_kw.strip(), case=False, regex=False)]
    if tags_sel:
        want = set(tags_sel)
        view = view[
            view["tags"].apply(
                lambda t: want <= set(parse_tags(t)) if tag_all else bool(want & set(parse_tags(t)))
            )
        ]
    if kw.strip():
        hay = (
            view["title"] + " " + view["concept"] + " " + view["source"] + " "
            + view["tags"] + " " + view["body"]
        )
        mask = pd.Series(True, index=view.index)
        for tok in kw.split():
            mask &= hay.str.contains(tok, case=False, regex=False)
        view = view[mask]

    view_ids = view["id"].tolist()
    bc = st.columns([1.4, 1.4, 1.2, 3])
    bc[0].button("보이는 문제 전체 선택", on_click=pick_ids, args=(view_ids, "add"))
    bc[1].button("보이는 문제 전체 해제", on_click=pick_ids, args=(view_ids, "remove"))
    bc[2].button("선택 모두 해제", on_click=pick_ids, args=(view_ids, "clear"))

    with st.expander("🎲 보이는 문제 중 랜덤으로 담기"):
        rc = st.columns([1, 1, 3])
        n_pick = rc[0].number_input("개수", 1, 100, min(10, max(len(view), 1)), key="x_n")
        rc[1].button("랜덤으로 담기", on_click=autofill, args=(view_ids, n_pick))
        rc[2].caption("현재 선택이 랜덤 결과로 바뀌어요.")

    if view.empty:
        st.info("조건에 맞는 문제가 없어요.")
    else:
        sel_now = set(s["x_sel"])
        base = pd.DataFrame(
            {
                "선택": [i in sel_now for i in view_ids],
                "id": view_ids,
                "제목": view["title"].tolist(),
                "단원": view["unit"].tolist(),
                "난이도": view["difficulty"].tolist(),
                "유형": view["type"].tolist(),
                "출처": view["source"].tolist(),
                "태그": view["tags"].tolist(),
                "배점": view["points"].tolist(),
                "최근 출제": view["last_used"].tolist(),
                "본문": [b[:40].replace("\n", " ") for b in view["body"]],
            }
        )
        sig = hashlib.md5("|".join(view_ids).encode()).hexdigest()[:8]
        picked = st.data_editor(
            base,
            key=f"x_pick_{s['x_ver']}_{sig}",  # 필터/일괄선택이 바뀌면 표 상태를 새로 시작
            hide_index=True,
            use_container_width=True,
            height=min(420, 38 + 35 * len(base)),
            disabled=[c for c in base.columns if c != "선택"],
            column_config={"선택": st.column_config.CheckboxColumn("선택")},
        )
        checked = dict(zip(picked["id"], picked["선택"]))
        cur = s["x_sel"]
        # 필터 밖에서 이미 고른 문제는 유지, 보이는 문제는 체크 상태를 반영
        s["x_sel"] = [i for i in cur if checked.get(i, True)] + [
            i for i in picked["id"] if checked[i] and i not in cur
        ]

    sel = s["x_sel"]
    hidden = len([i for i in sel if i not in set(view_ids)])
    bc[3].caption(
        f"보이는 문제 {len(view)}개 · 선택됨 {len(sel)}개"
        + (f" (필터 밖 {hidden}개 포함)" if hidden else "")
    )
    if not sel:
        st.info("위 표에서 체크박스로 문제를 선택해 주세요.")
        return

    # ③ 순서
    st.subheader("③ 순서 조정")
    group = st.checkbox("유형별로 묶기 (객관식 → 단답형 → 서술형)", True, key="x_group")
    by_id = pool.set_index("id")
    order_df = pd.DataFrame(
        {
            "순서": list(range(1, len(sel) + 1)),
            "id": sel,
            "제목": [
                by_id.loc[i, "title"] if isinstance(by_id.loc[i, "title"], str) else ""
                for i in sel
            ],
            "단원": [by_id.loc[i, "unit"] for i in sel],
            "난이도": [int(by_id.loc[i, "difficulty"]) for i in sel],
            "유형": [by_id.loc[i, "type"] for i in sel],
            "배점": [int(by_id.loc[i, "points"] or 0) for i in sel],
            "본문": [by_id.loc[i, "body"][:36].replace("\n", " ") for i in sel],
        }
    )
    sig = hashlib.md5("|".join(sel).encode()).hexdigest()[:8]
    edited = st.data_editor(
        order_df,
        key=f"x_order_{sig}",
        hide_index=True,
        use_container_width=True,
        disabled=["id", "제목", "단원", "난이도", "유형", "배점", "본문"],
        column_config={"순서": st.column_config.NumberColumn("순서", min_value=1, step=1)},
    )
    ed = edited.copy()
    ed["_t"] = ed["유형"].map(TYPE_ORDER).fillna(9)
    ed = ed.sort_values(["_t", "순서"] if group else ["순서"], kind="stable")
    ordered_ids = ed["id"].tolist()
    problems = fetch_problems(ordered_ids)
    total = sum(int(p.get("points") or 0) for p in problems)
    st.caption(f"총 {len(problems)}문제 · 총점 {total}점")

    cfg = dict(
        title=title, subject=subject, period=period, minutes=int(minutes),
        show_name=show_name, show_date=show_date, show_score=show_score,
        show_total=show_total, show_points=show_points, paper=paper,
        font_pt=font_pt, layout="fixed" if fixed else "auto",
        per_col=per_col, gap_mm=gap_mm, total=total, answer_mode=False,
    )
    exam_html = build_exam_html(problems, cfg)
    ans_html = build_exam_html(
        problems,
        {**cfg, "answer_mode": True, "layout": "auto", "gap_mm": 4,
         "title": f"{title} (정답 및 해설)"},
    )

    # ④ 미리보기 / 내보내기
    st.subheader("④ 미리보기 · 내보내기")
    stamp = dt.date.today().strftime("%Y%m%d")
    d = st.columns(3)
    d[0].download_button(
        "📄 시험지 HTML 다운로드", exam_html, file_name=f"exam_{stamp}.html", mime="text/html"
    )
    d[1].download_button(
        "✅ 정답·해설 HTML 다운로드", ans_html, file_name=f"exam_{stamp}_answer.html",
        mime="text/html",
    )
    d[2].button("📌 출제 이력에 기록", on_click=record_used, args=(ordered_ids,))
    st.caption(
        "다운로드한 HTML을 브라우저(크롬 권장)로 열고 인쇄(Ctrl+P) → 'PDF로 저장'. "
        "용지 크기를 설정과 같게, 여백은 '없음'으로 맞추세요. 수식 표시에 인터넷 연결이 필요해요."
    )
    components.html(exam_html, height=1100, scrolling=True)


with tab_exam:
    render_exam_tab()