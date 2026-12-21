#!/usr/bin/env python3
"""把 Repo 內容整理成 MkDocs 網站的原始檔目錄(暫存區 ``.site_src/``)。

為什麼需要這一步?
    * Repo 的目錄結構是為「教學與協作」設計的,不是為網站設計的。
    * 解答(``labs/*/solution/``)只能在 ``release_schedule.toml`` 規定的日期之後
      才出現在網站上,這個判斷集中在這支腳本,不必手動改網站設定。

用法::

    python scripts/build_docs.py              # 以今天日期建置暫存區
    python scripts/build_docs.py --today 2026-11-01   # 模擬某一天(測試用)
    mkdocs build                              # 之後再用 MkDocs 產生 site/

需要 Python >= 3.11(使用標準函式庫 ``tomllib``,無第三方相依)。
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / ".site_src"

# 要放進網站的根目錄文件(README 會變成首頁 index.md)
ROOT_DOCS = [
    "syllabus.md",
    "schedule.md",
    "FAQ.md",
    "glossary.md",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
]

# 要整個複製的資料夾(只複製網站會用到的檔案類型)
CONTENT_DIRS = [
    "lectures",
    "labs",
    "assignments",
    "projects",
    "exams",
    "quizzes",
    "references",
    "study-guide",
    "notebooks",
    "slides",
]

# 各資料夾允許的副檔名。注意:labs 只放 .md,因此 starter/solution 的 .py 不會被整包複製。
ALLOWED_SUFFIXES = {".md", ".html", ".pdf", ".png", ".svg", ".jpg", ".jpeg", ".gif"}

# slides/ 另外收錄可下載的投影片格式:JianBauDau 的 JSON 與 PPTX(學生下載用)。
# 其他資料夾不受影響,避免把 JSON 測試資料等整包複製到網站。
SLIDE_SUFFIXES = ALLOWED_SUFFIXES | {".json", ".pptx"}

# MathJax 設定:讓 $...$ 與 $$...$$ 能在網站上渲染
MATHJAX_JS = r"""window.MathJax = {
  loader: {load: ["[tex]/boldsymbol"]},
  tex: {
    packages: {"[+]": ["boldsymbol"]},
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex"
  },
  startup: {
    ready: () => {
      MathJax.startup.defaultReady();
      document$.subscribe(() => {
        MathJax.startup.promise = MathJax.startup.promise.then(() => {
          MathJax.startup.output.clearCache();
          MathJax.typesetClear();
          MathJax.texReset();
          return MathJax.typesetPromise();
        });
"""


def load_release_dates(today_tz: str | None = None) -> tuple[dict[str, dt.date], ZoneInfo]:
    """讀取 ``release_schedule.toml``,回傳 (實驗代號 -> 釋出日期, 時區)。"""
    path = ROOT / "release_schedule.toml"
    if not path.exists():
        return {}, ZoneInfo(today_tz or "UTC")
    with path.open("rb") as f:
        data = tomllib.load(f)
    tz = ZoneInfo(data.get("timezone", "UTC"))
    dates = {k: v for k, v in data.get("solutions", {}).items() if isinstance(v, dt.date)}
    return dates, tz


def copy_content(stage: Path, *, study: set[str]) -> int:
    """複製文件與資源到暫存區,回傳複製的檔案數。"""
    count = 0

    # 首頁:README.md -> index.md
    shutil.copyfile(ROOT / "README.md", stage / "index.md")
    count += 1

    # 授權:LICENSE 沒有副檔名,MkDocs 不會處理,故包成 Markdown 頁面
    lic = ROOT / "LICENSE"
    if lic.exists():
        (stage / "LICENSE.md").write_text(
            "# 授權\n\n```text\n" + lic.read_text(encoding="utf-8") + "\n```\n", encoding="utf-8"
        )
        count += 1

    for name in ROOT_DOCS:
        src = ROOT / name
        if src.exists():
            shutil.copyfile(src, stage / name)
            count += 1

    for folder in CONTENT_DIRS:
        base = ROOT / folder
        if not base.exists():
            continue
        for src in base.rglob("*"):
            if folder == "slides" and src.name == "FORMATS.md":
                continue  # 老師用的格式說明,不放進學生網站
            allowed = SLIDE_SUFFIXES if folder == "slides" else ALLOWED_SUFFIXES
            if not src.is_file() or src.suffix.lower() not in allowed:
                continue
            dest = stage / src.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
            count += 1

    # 圖片素材
    figures = ROOT / "assets" / "figures"
    if figures.exists():
        for src in figures.rglob("*"):
            if src.is_file() and src.suffix.lower() in ALLOWED_SUFFIXES:
                dest = stage / src.relative_to(ROOT)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dest)
                count += 1
    generated = generate_html_slides(stage)
    # 下載頁同時提供 HTML 網頁版與 .jbd.json 可編輯檔;子資料夾內不列入下載頁的 .jbd.json 不發佈。
    slides_stage = stage / "slides"
    if slides_stage.exists():
        for js in list(slides_stage.rglob("*.jbd.json")):
            if js.parent != slides_stage:
                js.unlink()
                count -= 1
    mark_self_study_headings(stage, study)
    count += len(generated) + write_slides_index(stage, generated, study=study)
    return count


SLIDE_FORMATS = {
    "jbd.json": "JianBauDau 投影片(JSON,需用 JianBauDau 播放器或編輯器開啟)",
    "pptx": "PowerPoint(PPTX)",
    "pdf": "PDF(可列印)",
    "html": "網頁(HTML,可離線開啟)",
}


# 只有投影片下載頁載入解析腳本，未解析時連到公開的 Player 發布清單。
PLAYER_RELEASES_URL = "https://github.com/ndhuccc/IDL115/releases?q=player"
PLAYER_SCRIPT = "jianbaudau-player.js"


SLIDE_SHORT = {"jbd.json": "JianBauDau", "pptx": "PowerPoint", "pdf": "PDF", "html": "HTML"}


def lecture_videos() -> dict[str, str]:
    """``lecture_videos.toml`` 的 {講義 stem: 影片網址};檔案不存在或格式錯誤時回傳空字典。"""
    p = ROOT / "lecture_videos.toml"
    if not p.exists():
        return {}
    try:
        with p.open("rb") as f:
            data = tomllib.load(f).get("videos", {})
    except (OSError, tomllib.TOMLDecodeError) as exc:
        print(f"[警告] 無法讀取 lecture_videos.toml,下載頁不顯示影片連結:{exc}")
        return {}
    return {str(k): str(v) for k, v in data.items() if str(v).startswith("https://")}


def video_cell(stem: str, videos: dict[str, str]) -> str:
    url = videos.get(stem)
    return f'<a href="{url}" target="_blank" rel="noopener">觀看</a>' if url else "—"


def lecture_title(stem: str) -> str:
    """講義(lectures/<stem>.md)第一個標題,去掉「第N週」開頭;找不到回傳空字串。"""
    p = ROOT / "lectures" / f"{stem}.md"
    if not p.exists():
        return ""
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            return re.sub(r"^第\s*\d+\s*週\s*", "", line[2:].strip())
    return ""


def schedule_kp_labels() -> dict[str, str]:
    """從 schedule.md 的講義連結 ``[KPNN 標題](lectures/<stem>.md)`` 取得 {stem: "KPNN 標題"}。"""
    p = ROOT / "schedule.md"
    if not p.exists():
        return {}
    text = p.read_text(encoding="utf-8")
    pat = re.compile(r"\[(KP\d{2} [^\]]+)\]\(lectures/([^)#]+)\.md\)")
    out = {m.group(2): m.group(1) for m in pat.finditer(text)}
    # 沒有對應講義的簡報(例如跨 KP 合併版)改用投影片欄的連結文字;講義的標題優先。
    deck = re.compile(r"\[(KP\d{2}[^\]]*)\]\(slides/([^)#/]+)\.jbd\.json\)")
    for m in deck.finditer(text):
        out.setdefault(m.group(2), m.group(1))
    return out


def self_study_stems() -> tuple[set[str], set[str]]:
    """讀取自主學習標記，另收集加上 .self-study-nav 的側欄項目。"""
    path = ROOT / "schedule.md"
    if not path.exists():
        return set(), set()
    links = re.findall(
        r"\]\((?:lectures/(?:en/)?|slides/)(lec[\w.-]+?)(?:\.md|\.jbd\.json)\)"
        r"\{ \.self-study( \.self-study-nav)? \}",
        path.read_text(encoding="utf-8"),
    )
    study, nav_study = set(), set()
    for stem, nav_marker in links:
        stem = stem.removesuffix("-en").removesuffix("-with-comics")
        study.add(stem)
        if nav_marker:
            nav_study.add(stem)
    return study, nav_study


def self_study_css(study: set[str], nav_study: set[str]) -> str:
    selectors = [".md-typeset .self-study"]
    lecture_stems = sorted(
        stem for stem, week in schedule_weeks().items()
        if stem in nav_study or (week == 7 and stem in study)
    )
    if lecture_stems:
        lecture_paths = ", ".join(f'[href$="{stem}/"]' for stem in lecture_stems)
        selectors.append(f".md-nav--primary a.md-nav__link:is({lecture_paths})")
        # Material 使用 ./ 連到目前講義，手機版也會顯示切換目錄的標籤。
        selectors.append(
            f'html:has(link[rel="canonical"]:is({lecture_paths})) '
            ".md-nav--primary .md-nav__link--active"
        )
    return ",\n".join(selectors) + " { color: #7c3aed; font-weight: 600; }\n"


def mark_self_study_headings(stage: Path, study: set[str]) -> None:
    """只在網站用的講義副本為主標題加上自主學習樣式。"""
    for note in (stage / "lectures").rglob("*.md"):
        if note.stem.removesuffix("-en") in study:
            text = note.read_text(encoding="utf-8")
            marked = re.sub(r"^(# [^\n]+)$", r"\1 { .self-study }", text, count=1, flags=re.MULTILINE)
            note.write_text(marked, encoding="utf-8")


def schedule_weeks() -> dict[str, int]:
    """從 schedule.md 的表格列取得 {講義 stem: 週次};同一份 lecNN 檔可橫跨兩週(例如第 5、6 週)。"""
    p = ROOT / "schedule.md"
    out: dict[str, int] = {}
    if not p.exists():
        return out
    row = re.compile(r"^\|\s*(\d+)\s*\|")
    link = re.compile(r"\]\(lectures/([^)#/]+)\.md\)")
    for line in p.read_text(encoding="utf-8").splitlines():
        m = row.match(line)
        if m:
            for stem in link.findall(line):
                out.setdefault(stem, int(m.group(1)))
    return out


def english_title(stem: str) -> str:
    """英文講義(lectures/en/<stem>.md)第一個標題,去掉「KPNN 」前綴;沒有英文版回傳空字串。"""
    p = ROOT / "lectures" / "en" / f"{stem}.md"
    if not p.exists():
        return ""
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            return re.sub(r"^KP\d{2}\s+", "", line[2:].strip())
    return ""


def deck_english_title(stem: str) -> str:
    """英文版簡報(slides/<stem>-en.jbd.json)的標題,去掉「KPNN 」前綴;沒有則回傳空字串。"""
    p = ROOT / "slides" / f"{stem}-en.jbd.json"
    if not p.exists():
        return ""
    try:
        title = json.loads(p.read_text(encoding="utf-8")).get("metadata", {}).get("title", "")
    except (OSError, ValueError):
        return ""
    return re.sub(r"^KP\d{2}\s+", "", str(title).strip())


def slide_label(stem: str, kp_labels: dict[str, str]) -> tuple[str, str]:
    """投影片檔的顯示名稱與排序鍵:優先用進度表的「KPNN 標題」,漫畫版加註。"""
    base, comics = (stem[: -len("-with-comics")], True) if stem.endswith("-with-comics") else (stem, False)
    label = kp_labels.get(base) or lecture_title(base)
    if not label:
        return "", stem
    key = label if label.startswith("KP") else "~" + label
    return (f"{label}(漫畫版)" if comics else label), key + ("1" if comics else "0")


HTML_SKILL = ROOT / ".agents" / "skills" / "slides-to-html"


def generate_html_slides(stage: Path) -> set[str]:
    """把 slides/ 第一層的 ``.jbd.json`` 轉成離線 HTML,放進網站暫存區,回傳成功產生的檔名。

    轉換器是專案技能 ``.agents/skills/slides-to-html``(需要 Node.js 與 ``npm ci``)。
    缺少 Node.js 或套件時只警告並略過,下載頁就退回只列 JSON;已有同名手作 ``.html`` 的不覆蓋。
    """
    base = ROOT / "slides"
    script = HTML_SKILL / "scripts" / "jbd_to_html.mjs"
    if not base.exists() or not script.exists():
        return set()
    sources = sorted(p for p in base.glob("*.jbd.json") if not (base / (p.name[: -len(".jbd.json")] + ".html")).exists())
    if not sources:
        return set()
    node = shutil.which("node")
    if not node or not (HTML_SKILL / "node_modules" / "katex").exists():
        print("[警告] 找不到 Node.js 或 slides-to-html 的套件(請在 .agents/skills/slides-to-html 執行 npm ci),本次不產生簡報 HTML。")
        return set()
    out = stage / "slides"
    out.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(sources), 20):  # 分批,避免命令列過長
        r = subprocess.run([node, str(script), "--out-dir", str(out), *map(str, sources[i : i + 20])],
                           capture_output=True, text=True, encoding="utf-8")
        sys.stdout.write(r.stdout)
        sys.stderr.write(r.stderr)
    wanted = {p.name[: -len(".jbd.json")] + ".html" for p in sources}
    return {p.name for p in out.glob("*.html")} & wanted


def write_slides_index(
    stage: Path, generated: frozenset[str] | set[str] = frozenset(),
    *, study: frozenset[str] | set[str] = frozenset(),
) -> int:
    """產生網站的投影片下載頁(取代 slides/README.md),依週次列出各格式的檔案。

    檔名規則:``lecNN.<格式>``(該週正課)或 ``lecNN-<slug>.<格式>``(該週的補充/自主學習教材)。
    """

    base = ROOT / "slides"
    if not base.exists():
        return 0
    lecture_re = re.compile(r"^(lec\d{2})(?:-([a-z0-9][a-z0-9-]*))?\.(jbd\.json|pptx|pdf|html)$")
    kp_labels = schedule_kp_labels()
    sched_week = schedule_weeks()
    videos = lecture_videos()
    weeks: dict[str, dict[str, list[tuple[str, str]]]] = {}
    others: list[str] = []
    for p in sorted(base.iterdir()):
        if not p.is_file() or p.name in ("README.md", "FORMATS.md", PLAYER_SCRIPT):
            continue
        m = lecture_re.match(p.name)
        if m:
            lec, slug, fmt = m.group(1), m.group(2) or "", m.group(3)
            core = slug[: -len("-en")] if slug.endswith("-en") else slug
            core = core[: -len("-with-comics")] if core.endswith("-with-comics") else core
            n = sched_week.get(lec if core == "" else f"{lec}-{core}", int(lec[3:]))
            week = f"week{n:02d}"
            stem = lec if slug == "" else f"{lec}-{slug}"
            weeks.setdefault(week, {}).setdefault(stem, []).append((fmt, p.name))
            html_name = p.name[: -len(".jbd.json")] + ".html"
            if fmt == "jbd.json" and html_name in generated:
                weeks[week][stem].append(("html", html_name))  # 建置時由 JSON 轉出的離線網頁
        else:
            others.append(p.name)

    has_json = any(f == "jbd.json" for w in weeks.values() for items in w.values() for f, _ in items)

    lines = ["# 投影片下載(Slides)", "",
             "每週的投影片提供兩種下載:**HTML 網頁版**(單一檔案、不需安裝任何軟體,用瀏覽器開啟即可,也能離線觀看;"
             "←→ 或空白鍵換頁,F 全螢幕,N 顯示講者備註),以及 **JBD**(JianBauDau 原生檔 `.jbd.json`,"
             "用 JianBauDau 播放器開啟或繼續編輯)。PPTX、PDF 可直接用一般軟體開啟。", "",
             "同一週可以有多份教材:沒有後綴的是該週正課,"
             "有後綴的(例如 `lec02-parameter-estimation`)是補充或自主學習教材。", "",
             "有教學影片的教材,可在「影片 Video」欄點「觀看」,用瀏覽器直接播放(新分頁開啟)。", ""]
    if study:
        lines += ['<span class="self-study">藍紫色標題</span>表示自主學習單元。', ""]
    if has_json:  # 有 JBD 檔可下載時,一併提供播放器
        lines += ["## JianBauDau 播放器", "",
                  f'- <a href="{PLAYER_RELEASES_URL}" data-jbd-player="portable">下載 Windows 免安裝版</a>',
                  f'- <a href="{PLAYER_RELEASES_URL}" data-jbd-player="setup">下載 Windows 安裝版</a>',
                  "- 若開啟 GitHub 發布頁，請展開最新正式 Player 版本的 Assets，選擇所需檔案（安裝版檔名含 `Setup`）。",
                  "- 開啟方式:執行播放器後按 Ctrl+O 選擇 `.jbd.json` 檔,或把檔案拖進視窗。",
                  "- 第一次執行時 Windows 可能出現安全性提示,請確認下載來源是本頁連結。", "",
                  f'<script src="{PLAYER_SCRIPT}" defer></script>', ""]
    if not weeks and not others:
        lines.append("目前尚無投影片。")
    if weeks:
        # 一週一個頁籤、一個頁籤一張表(pymdownx.tabbed);週次多、檔案多時不會擠成一張大表。
        lines += ["同一週的所有教材在該週的頁籤裡,請點選週次。", ""]
        for wk in sorted(weeks):
            num = int(wk[4:])
            lines += [f'=== "第 {num} 週"', "", "    | 教材 | Chinese | English | 影片 Video |", "    |---|---|---|---|"]
            # 英文版(檔名以 -en 結尾,且有對應的中文版)併入同一列的 English 欄。
            en_of = {st[: -len("-en")]: st for st in weeks[wk] if st.endswith("-en") and st[: -len("-en")] in weeks[wk]}
            en_stems = set(en_of.values())

            def order(stem: str) -> str:
                lab = slide_label(stem, kp_labels)
                return lab[1] if lab[0] else "~~" + stem

            def cell(items: list[tuple[str, str]]) -> str:
                return " · ".join(
                    f'<a href="{n}" download>JBD</a>' if f == "jbd.json" else f"[{SLIDE_SHORT.get(f, f)}]({n})"
                    for f, n in sorted(items, key=lambda t: t[0])) or "—"

            # 只有英文版、沒有對應中文版的 -en 檔(例如中文版已移除):名稱取自中文 stem 的標題,檔案放 English 欄。
            en_only = {st for st in weeks[wk] if st.endswith("-en") and st not in en_stems}

            def order_all(stem: str) -> str:
                return order(stem[: -len("-en")]) + "~" if stem in en_only else order(stem)

            for stem in sorted((x for x in weeks[wk] if x not in en_stems), key=order_all):
                if stem in en_only:
                    base = stem[: -len("-en")]
                    label = slide_label(base, kp_labels)[0] or stem
                    en_title = english_title(base) or deck_english_title(base)
                    if en_title:
                        label += "<br>" + en_title
                    if base in study:
                        label += " { .self-study }"
                    lines.append(f"    | {label} | — | {cell(weeks[wk][stem])} | {video_cell(base, videos)} |")
                    continue
                label = slide_label(stem, kp_labels)[0] or ("本週正課" if re.fullmatch(r"lec\d{2}", stem) else stem)
                core_stem = stem[: -len("-with-comics")] if stem.endswith("-with-comics") else stem
                en_title = english_title(core_stem) or deck_english_title(core_stem)
                if en_title:
                    label += "<br>" + en_title + ("(Comics)" if stem.endswith("-with-comics") else "")
                if core_stem in study:
                    label += " { .self-study }"
                en_items = weeks[wk].get(en_of.get(stem, "\0"), [])
                lines.append(f"    | {label} | {cell(weeks[wk][stem])} | {cell(en_items)} | {video_cell(core_stem, videos)} |")
            lines.append("")
    if others:
        lines += ["## 其他檔案", ""] + [f"- [{name}]({name})" for name in others] + [""]

    dest = stage / "slides" / "README.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if has_json:
        shutil.copyfile(base / PLAYER_SCRIPT, dest.parent / PLAYER_SCRIPT)
        return 2
    return 1


def rewrite_links(stage: Path) -> None:
    """修正「在 GitHub 上正常、在網站上失效」的連結。

    * 資料夾連結 ``](labs/)``  ->  ``](labs/README.md)``(GitHub 會顯示資料夾,MkDocs 不會)
    * ``](LICENSE)``           ->  ``](LICENSE.md)``(對應上面包裝後的授權頁)
    """
    for md in stage.rglob("*.md"):
        text = md.read_text(encoding="utf-8")
        new = text
        for folder in CONTENT_DIRS:
            new = new.replace(f"]({folder}/)", f"]({folder}/README.md)")
            new = new.replace(f"](./{folder}/)", f"](./{folder}/README.md)")
        new = new.replace("](LICENSE)", "](LICENSE.md)")
        # 網站只發佈 HTML 網頁版:指向 slides/<名稱>.jbd.json 的連結,改指向同名 .html(若存在)
        new = re.sub(
            r"\]\(((?:\.{1,2}/)*)slides/([^)#\s/]+)\.jbd\.json((?:#[^)\s]*)?)\)",
            lambda m: (f"]({m.group(1)}slides/{m.group(2)}.html{m.group(3)})"
                       if (stage / "slides" / f"{m.group(2)}.html").exists() else m.group(0)),
            new,
        )
        if new != text:
            md.write_text(new, encoding="utf-8")


def publish_due_solutions(stage: Path, today: dt.date, dates: dict[str, dt.date]) -> list[str]:
    """對「日期已到」的實驗,產生 ``labs/<lab>/solution.md``,回傳已釋出的代號。"""
    released: list[str] = []
    for lab, due in sorted(dates.items()):
        if today < due:
            continue
        sol_dir = ROOT / "labs" / lab / "solution"
        if not sol_dir.is_dir():
            print(f"[警告] release_schedule.toml 列出 {lab},但找不到 {sol_dir}")
            continue
        parts = [f"# {lab} 參考解答\n", f"> 釋出日期:{due.isoformat()}\n"]
        for py in sorted(sol_dir.glob("*.py")):
            parts.append(f"\n## `{py.name}`\n\n```python\n{py.read_text(encoding='utf-8')}\n```\n")
        out = stage / "labs" / lab / "solution.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(parts), encoding="utf-8")
        released.append(lab)
    return released


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--today", help="模擬今天日期(YYYY-MM-DD),預設為設定時區的今天")
    args = parser.parse_args()

    dates, tz = load_release_dates()
    today = dt.date.fromisoformat(args.today) if args.today else dt.datetime.now(tz).date()

    # 每次都從乾淨的暫存區開始,避免殘留已撤回的內容
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)

    study, nav_study = self_study_stems()
    n = copy_content(STAGE, study=study)
    rewrite_links(STAGE)
    released = publish_due_solutions(STAGE, today, dates)

    # 側邊導覽的順序:依 schedule.md 的週次與輸入順序(MkDocs 預設會按檔名排序)
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import sync_nav
        sync_nav.main()
    except Exception as exc:  # 導覽順序失敗不應擋住建置
        print(f"[警告] 無法更新 mkdocs.yml 的 nav:{exc}")

    css = STAGE / "stylesheets"
    css.mkdir(exist_ok=True)
    (css / "self-study.css").write_text(self_study_css(study, nav_study), encoding="utf-8")

    js = STAGE / "javascripts"
    js.mkdir(exist_ok=True)
    (js / "mathjax.js").write_text(MATHJAX_JS, encoding="utf-8")

    print(f"今天:{today}｜複製 {n} 個檔案｜已釋出解答:{released or '無'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
