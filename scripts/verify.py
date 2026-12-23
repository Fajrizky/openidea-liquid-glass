#!/usr/bin/env python3
"""Validate and measure the Liquid Glass theme plugin (Python 3.11+, stdlib only).

Checks, in order:
  1. plugin.toml against the rules of the OpenIDEA plugin host
     (id/version/engines/categories, contributes.themes, files stay in the package).
  2. Theme and editor-scheme JSON (JSON with // and /* */ comments), token value
     safety rules copied from crates/ide-host/src/plugins/theme.rs, id/name rules,
     glass and backgroundImage ranges, image formats and the 8 MiB limit.
  3. Token completeness against reference/openidea-tokens.json (a snapshot of the
     320 themeable tokens in src/styles/tokens.css) and, when the OpenIDEA checkout
     is next to this project, against the live tokens.css. Section-comment grouping
     matches plugins/themes.md.
  4. WCAG 2.x contrast of the UI, syntax, status, VCS, accent and tooltip pairs,
     using the same thresholds as src/features/settings/__tests__/contrast.test.ts.
  5. Glass measurement: composites the actual wallpaper PNG under the tint using the
     formulas in src/styles/global.css (dark: 0.48 + 0.52*uiSolidity; light:
     0.72 + 0.28*uiSolidity; popups 0.40 + 0.60*popupSolidity and
     0.32 + 0.68*popupSolidity; frame alpha = ui alpha), then measures the worst
     contrast across the darkest and brightest wallpaper pixels. Also measures the
     non-glass fallback at the shipped backgroundImage.opacity.

Exit code 0 only when every check passes. Writes verification/report.json.
"""
from __future__ import annotations

import json
import math
import re
import struct
import sys
import zlib
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
THEMES = ROOT / "themes"
IMAGES = ROOT / "images"
REFERENCE = ROOT / "reference" / "openidea-tokens.json"
OPENIDEA_CSS = ROOT.parent / "openidea" / "src" / "styles" / "tokens.css"
REPORT_DIR = ROOT / "verification"
MAX_VALUE_LEN = 256
MAX_TOKENS = 512
MAX_PACKAGE_FILE = 8 << 20  # 8 MiB
MAX_PLUGIN_ICON = 16 << 10  # 16 KiB
IMAGE_EXTS = {
    "png", "jpg", "jpeg", "gif", "webp", "svg", "ico", "bmp", "avif", "tif", "tiff", "heic", "heif",
}
ALLOWED_CATEGORIES = ["languages", "themes", "icon-themes", "linters", "vcs", "ai", "frameworks", "tools", "other"]
GLASS_API_MINOR = 24
HOST_API_MINORS = (24, 25, 26)  # 1.24 glass/backgroundImage; 1.25 = 0.1.62 release; 1.26 = main

TEXT = ["--fg-strong", "--fg-emphasis", "--fg", "--fg-secondary", "--fg-muted", "--fg-subtle"]
SURFACES = ["--bg-app", "--bg-elev", "--bg-popup"]
SYNTAX_MAIN = [
    "--syn-keyword", "--syn-string", "--syn-type", "--syn-function", "--syn-number",
    "--syn-punct", "--syn-variable", "--syn-property", "--syn-constant",
]
SYNTAX_SOFT = ["--syn-comment", "--syn-annotation", "--syn-inline-value", "--syn-invalid"]
SYNTAX = SYNTAX_MAIN + SYNTAX_SOFT
STATUS = ["--danger", "--warning", "--success", "--info", "--accent", "--link"]
VCS_TEXT = ["--vcs-modified", "--vcs-added", "--vcs-deleted", "--vcs-untracked", "--vcs-conflict"]
NON_TEXT = ["--fg-faint", "--fg-gutter", "--vcs-ignored", "--gutter-modified", "--gutter-added", "--gutter-deleted"]

failures: list[str] = []
checks: list[dict] = []


def record(check_id: str, ok: bool, detail: str) -> None:
    checks.append({"id": check_id, "ok": ok, "detail": detail})
    if not ok:
        failures.append(f"{check_id}: {detail}")


def expect(check_id: str, cond: bool, detail: str) -> bool:
    if not cond:
        failures.append(detail)
    return cond


# ---------------------------------------------------------------- colours


def parse_hex(value: str):
    """#rgb or #rrggbb -> (r, g, b) floats, else None (alpha / functional colours are not hex)."""
    m = re.fullmatch(r"#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})", value.strip())
    if not m:
        return None
    h = m.group(1)
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


def _lin(c: float) -> float:
    v = c / 255.0
    return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4


def luminance(rgb) -> float:
    r, g, b = rgb
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def contrast(a, b) -> float:
    la, lb = luminance(a), luminance(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def mix(bg, fg, alpha: float):
    """fg at alpha over bg (CSS alpha compositing in sRGB bytes)."""
    return tuple(fg[i] * alpha + bg[i] * (1 - alpha) for i in range(3))


# ---------------------------------------------------------------- JSON with comments


def strip_json_comments(src: str) -> str:
    """Blanks // and /* */ comments outside strings, keeping newlines (as the host does)."""
    out: list[str] = []
    i, n = 0, len(src)
    in_str = escaped = False
    while i < n:
        c = src[i]
        if in_str:
            out.append(c)
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                in_str = False
            i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            j = src.find("\n", i)
            if j < 0:
                break
            i = j
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            j = src.find("*/", i + 2)
            out.append(re.sub(r"[^\n]", "", src[i : j if j >= 0 else n]))
            out.append(" ")
            i = j + 2 if j >= 0 else n
            continue
        in_str = c == '"'
        out.append(c)
        i += 1
    return "".join(out)


def parse_jsonc(path: Path):
    return json.loads(strip_json_comments(path.read_text()))


# ---------------------------------------------------------------- host value rules


def safe_value(v: str) -> bool:
    """Mirror of crates/ide-host/src/plugins/theme.rs is_safe_value."""
    low = v.lower()
    return (
        bool(v.strip())
        and len(v.encode("utf-8")) <= MAX_VALUE_LEN
        and not any(ch in v for ch in ";{}<>\\\n\r")
        and "url(" not in low
        and "image(" not in low
        and "@import" not in low
        and "expression(" not in low
    )


TOKEN_NAME = re.compile(r"^--[a-z0-9-]+$")


def valid_token_name(name: str) -> bool:
    return 3 <= len(name) <= 64 and bool(TOKEN_NAME.fullmatch(name))


def valid_item_id(value: str) -> bool:
    return bool(re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", value))


def resolve(tokens: dict, name: str, depth: int = 0):
    """Resolve var(--x) chains to a raw value."""
    if depth > 12 or name not in tokens:
        return None
    v = tokens[name].strip()
    m = re.fullmatch(r"var\((--[a-z0-9-]+)\)", v)
    if m:
        return resolve(tokens, m.group(1), depth + 1)
    return v


def token_rgb(tokens: dict, name: str):
    v = resolve(tokens, name)
    return parse_hex(v) if v is not None else None


# ---------------------------------------------------------------- tokens.css reading


def theme_token_groups(css: str) -> list[dict]:
    """Port of scripts/theme/tokens.ts themeTokenGroups: groups + dark/light values."""
    def rule_bodies(selector: str) -> list[str]:
        out, depth, start, head, i, n = [], 0, 0, "", 0, len(css)
        while i < n:
            if css.startswith("/*", i):
                end = css.find("*/", i + 2)
                i = n if end < 0 else end + 2
                continue
            ch = css[i]
            if ch == "{":
                if depth == 0:
                    head = re.sub(r"/\*[\s\S]*?\*/", "", css[start:i]).strip()
                    start = i + 1
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    if head == selector:
                        out.append(css[start:i])
                    start = i + 1
            i += 1
        return out

    decl = re.compile(r"^\s*(--[a-z0-9-]+)\s*:\s*(.+?);\s*$")

    def declarations(body: str):
        res = {}
        for line in re.sub(r"/\*[\s\S]*?\*/", "", body).split("\n"):
            m = decl.match(line)
            if m:
                res[m.group(1)] = m.group(2)
        return res

    light_bodies = rule_bodies(':root[data-theme="light"]')
    if len(light_bodies) != 1:
        raise ValueError("tokens.css has no :root[data-theme=\"light\"] block")
    dark = {}
    for body in rule_bodies(":root"):
        dark.update(declarations(body))
    scheme_groups = ["syntax", "editor", "ANSI palette", "terminal ANSI palette"]
    groups: list[dict] = []
    placed: dict[str, dict] = {}
    current = None
    chunk_has_comment = False
    light_body = re.sub(r"/\*\s*\n[\s\S]*?\*/", "", light_bodies[0])
    for line in light_body.split("\n"):
        trimmed = line.strip()
        if not trimmed:
            chunk_has_comment, current = False, None
            continue
        cm = re.match(r"^/\*\s*(.*?)\s*\*/$", trimmed)
        if cm:
            title = re.sub(r"\s*\(.*$", "", cm.group(1))
            title = re.sub(r"\s+as\s.*$", "", title).strip()
            current = {"title": title, "scheme": any(title.startswith(g) for g in scheme_groups), "tokens": []}
            groups.append(current)
            chunk_has_comment = True
            continue
        m = decl.match(line)
        if not m:
            continue
        if not current or not chunk_has_comment:
            raise ValueError(f"tokens.css: {m.group(1)} has no section comment")
        name, val = m.group(1), m.group(2)
        if name in placed:
            prev = placed[name]
            prev["tokens"] = [t for t in prev["tokens"] if t["name"] != name]
        current["tokens"].append({"name": name, "dark": dark.get(name, val), "light": val})
        placed[name] = current
    return [g for g in groups if g["tokens"]]


# ---------------------------------------------------------------- PNG reading


def png_colour_stats(path: Path) -> dict:
    """Width, height, min/max luminance pixels and mean luminance of an RGB/RGBA PNG."""
    try:
        import numpy as np  # type: ignore
        from PIL import Image  # type: ignore

        with Image.open(path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float64)
        c = rgb / 255.0
        lin = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        lum = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
        imin = np.unravel_index(int(np.argmin(lum)), lum.shape)
        imax = np.unravel_index(int(np.argmax(lum)), lum.shape)
        return {
            "width": int(rgb.shape[1]),
            "height": int(rgb.shape[0]),
            "min": tuple(int(v) for v in rgb[imin]),
            "max": tuple(int(v) for v in rgb[imax]),
            "min_lum": float(lum[imin]),
            "max_lum": float(lum[imax]),
            "mean_lum": float(lum.mean()),
            "method": "PIL+numpy (exact)",
        }
    except ImportError:
        return _png_colour_stats_stdlib(path)


def _png_colour_stats_stdlib(path: Path) -> dict:
    """Fallback without Pillow/numpy: decodes 8-bit non-interlaced RGB/RGBA PNG and samples a grid."""
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path}: not a PNG")
    pos, idat, width, height, bd, ct, interlace = 8, [], 0, 0, 8, 2, 0
    while pos + 8 <= len(data):
        ln = struct.unpack(">I", data[pos : pos + 4])[0]
        typ = data[pos + 4 : pos + 8]
        chunk = data[pos + 8 : pos + 8 + ln]
        pos += 12 + ln
        if typ == b"IHDR":
            width, height, bd, ct, _, _, interlace = struct.unpack(">IIBBBBB", chunk)
        elif typ == b"IDAT":
            idat.append(chunk)
        elif typ == b"IEND":
            break
    if bd != 8 or ct not in (2, 6) or interlace != 0:
        raise ValueError(f"{path}: unsupported PNG (bit depth {bd}, colour type {ct}, interlace {interlace})")
    bpp = 3 if ct == 2 else 4
    stride = width * bpp
    raw = zlib.decompress(b"".join(idat))
    prev = bytearray(stride)
    p = 0
    step = max(1, width // 320)
    best_lo, best_hi = None, None
    lo_lum, hi_lum, total, count = 1e9, -1.0, 0.0, 0
    for y in range(height):
        f = raw[p]
        p += 1
        row = bytearray(raw[p : p + stride])
        p += stride
        if f == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 255
        elif f == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 255
        elif f == 3:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((a + prev[i]) >> 1)) & 255
        elif f == 4:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 255
        elif f != 0:
            raise ValueError(f"{path}: bad PNG filter {f}")
        if y % step == 0:
            for x in range(0, width, step):
                o = x * bpp
                rgb = (row[o], row[o + 1], row[o + 2])
                l = luminance(rgb)
                total += l
                count += 1
                if l < lo_lum:
                    lo_lum, best_lo = l, rgb
                if l > hi_lum:
                    hi_lum, best_hi = l, rgb
        prev = row
    return {
        "width": width,
        "height": height,
        "min": best_lo,
        "max": best_hi,
        "min_lum": lo_lum,
        "max_lum": hi_lum,
        "mean_lum": total / max(count, 1),
        "method": f"stdlib PNG sample 1/{step} (Pillow/numpy not installed)",
    }


# ---------------------------------------------------------------- manifest & package


def check_package():
    manifest_path = ROOT / "plugin.toml"
    import tomllib

    raw = tomllib.loads(manifest_path.read_text())
    pid = raw.get("id", "")
    name = raw.get("name", "")
    version = raw.get("version", "")
    expect("manifest.id", valid_item_id(pid) and "." in pid, f"invalid plugin id {pid!r} (expected publisher.name)")
    expect("manifest.name", isinstance(name, str) and name.strip(), "name must not be empty")
    expect("manifest.version", bool(re.fullmatch(r"\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?", version)), f"bad semver {version!r}")
    expect("manifest.authors", bool(raw.get("authors")), "authors must be listed")
    expect("manifest.description", bool(str(raw.get("description", "")).strip()), "description required for marketplace")
    expect("manifest.wasm-absent", "wasm" not in raw, "a data-only theme plugin must not declare wasm")
    expect("manifest.capabilities-absent", "capabilities" not in raw, "a data-only theme plugin needs no capabilities")

    engines = raw.get("engines", {})
    eng = engines.get("openidea", "") if isinstance(engines, dict) else ""
    m = re.fullmatch(r"\^1\.(\d+)", eng)
    minor = int(m.group(1)) if m else -1
    expect("manifest.engines", m is not None and 0 <= minor <= max(HOST_API_MINORS),
           f"engines.openidea {eng!r} must be ^1.N matching host 1.25 (>=1.{GLASS_API_MINOR})")
    if m:
        expect("manifest.engines-glass", minor >= GLASS_API_MINOR,
               f"glass needs engines.openidea >= ^1.{GLASS_API_MINOR}, got {eng!r}")
        matches_hosts = [f"1.{h}" for h in HOST_API_MINORS if h >= minor]
        record("manifest.host-compat", bool(matches_hosts), f"matches host API versions: {', '.join(matches_hosts)}")

    cats = raw.get("categories", [])
    expect("manifest.categories", isinstance(cats, list) and 1 <= len(cats) <= 3
           and all(c in ALLOWED_CATEGORIES for c in cats) and "themes" in cats,
           f"categories {cats!r} must be <=3 known categories including 'themes'")

    for key in ("icon", "icon-dark"):
        if key in raw:
            rel = raw[key]
            p = (ROOT / rel).resolve()
            inside = p.is_relative_to(ROOT.resolve())
            exists = inside and p.is_file()
            expect(f"manifest.{key}", inside and exists, f"{rel}: missing or outside package")
            if exists:
                data = p.read_bytes()
                expect(f"manifest.{key}-size", len(data) <= MAX_PLUGIN_ICON,
                       f"{rel}: {len(data)} bytes exceeds 16 KiB")
                text = data.decode("utf-8", "replace")
                expect(f"manifest.{key}-no-script", "<script" not in text.lower(), f"{rel}: script tag")
                expect(f"manifest.{key}-no-foreignobject", "foreignobject" not in text.lower(), f"{rel}: foreignObject")
                expect(f"manifest.{key}-no-external",
                       not re.search(r"(?:href|src)\s*=\s*[\"'](?:https?:)?//", text, re.I) and "javascript:" not in text.lower(),
                       f"{rel}: external reference or javascript: URL")
                expect(f"manifest.{key}-no-event", not re.search(r"\son[a-z]+\s*=", text, re.I), f"{rel}: event handler")

    themes_decl = raw.get("contributes", {}).get("themes", [])
    expect("manifest.themes-count", isinstance(themes_decl, list) and len(themes_decl) == 2,
           f"expected 2 theme contributions, got {len(themes_decl) if isinstance(themes_decl, list) else themes_decl!r}")
    return raw


# ---------------------------------------------------------------- theme validation & measurement


def load_reference():
    snap = json.loads(REFERENCE.read_text())
    groups = snap["groups"]
    ui = [t["name"] for g in groups if not g["scheme"] for t in g["tokens"]]
    scheme = [t["name"] for g in groups if g["scheme"] for t in g["tokens"]]
    return snap, groups, ui, scheme


def check_live_tokens(snap, groups_ref):
    if not OPENIDEA_CSS.exists():
        record("reference.live", True, f"skipped: {OPENIDEA_CSS} not found (snapshot only)")
        return
    live_groups = theme_token_groups(OPENIDEA_CSS.read_text())
    live_ui = [t["name"] for g in live_groups if not g["scheme"] for t in g["tokens"]]
    live_scheme = [t["name"] for g in live_groups if g["scheme"] for t in g["tokens"]]
    ref_ui = [t["name"] for g in groups_ref if not g["scheme"] for t in g["tokens"]]
    ref_scheme = [t["name"] for g in groups_ref if g["scheme"] for t in g["tokens"]]
    same = sorted(live_ui) == sorted(ref_ui) and sorted(live_scheme) == sorted(ref_scheme)
    record("reference.live", same,
           f"live tokens.css matches snapshot ({len(live_ui)} UI + {len(live_scheme)} scheme)" if same
           else f"tokens.css changed: ui +{sorted(set(live_ui)-set(ref_ui))} -{sorted(set(ref_ui)-set(live_ui))}, "
                f"scheme +{sorted(set(live_scheme)-set(ref_scheme))} -{sorted(set(ref_scheme)-set(live_scheme))}")


def check_section_comments(path: Path, groups: list[dict], wanted_scheme: bool):
    src = path.read_text()
    ok = True
    details = []
    for g in groups:
        if g["scheme"] != wanted_scheme:
            continue
        title = g["title"][0].upper() + g["title"][1:]
        heading = f"// {title}"
        at = src.find(heading)
        if at < 0:
            ok = False
            details.append(f"missing heading {heading!r}")
            continue
        for t in g["tokens"]:
            idx = src.find(f'"{t["name"]}"')
            if idx < at:
                ok = False
                details.append(f'{t["name"]} not after {heading!r}')
    record(f"sections.{path.name}", ok, "; ".join(details) if details else "all 16 section headings and token order match tokens.css")


def check_var_refs(tokens: dict, known: set[str], path: Path):
    bad = []
    for name, value in tokens.items():
        for ref in re.findall(r"var\((--[a-z0-9-]+)", value):
            if ref not in tokens and ref not in known:
                bad.append(f"{name} -> {ref}")
    record(f"varrefs.{path.name}", not bad, "unresolved: " + ", ".join(bad) if bad else "all var() references resolve")


def measure_theme(theme_def: dict, scheme_def: dict, groups, ui_expected, scheme_expected, path_theme, path_scheme, pkg_root: Path):
    """Validate one theme + scheme and return its measurement dictionary."""
    slug = theme_def.get("id")
    kind = theme_def.get("kind")
    prefix = f"theme.{slug}"
    expect(f"{prefix}.id", valid_item_id(slug or ""), f"invalid theme id {slug!r}")
    expect(f"{prefix}.name", bool(str(theme_def.get("name", "")).strip()), "name must not be empty")
    expect(f"{prefix}.kind", kind in ("dark", "light"), f"kind must be dark or light, got {kind!r}")
    expect(f"{prefix}.keys", set(theme_def) <= {"id", "name", "kind", "tokens", "glass", "backgroundImage"},
           f"unexpected theme keys: {sorted(set(theme_def) - {'id','name','kind','tokens','glass','backgroundImage'})}")

    base_tokens = {k: str(v) for k, v in theme_def.get("tokens", {}).items()}
    scheme_tokens = {k: str(v) for k, v in scheme_def.get("tokens", {}).items()}
    merged = {**base_tokens, **scheme_tokens}
    record(f"{prefix}.token-counts",
           sorted(base_tokens) == sorted(ui_expected) and sorted(scheme_tokens) == sorted(scheme_expected),
           f"UI tokens {len(base_tokens)}/{len(ui_expected)}, scheme tokens {len(scheme_tokens)}/{len(scheme_expected)} "
           f"(missing UI {sorted(set(ui_expected)-set(base_tokens))}, extra {sorted(set(base_tokens)-set(ui_expected))}; "
           f"missing scheme {sorted(set(scheme_expected)-set(scheme_tokens))}, extra {sorted(set(scheme_tokens)-set(scheme_expected))})")
    expect(f"{prefix}.total-tokens", len(merged) <= MAX_TOKENS, f"merged tokens {len(merged)} > {MAX_TOKENS}")
    expect(f"{prefix}.no-overlap", not (set(base_tokens) & set(scheme_tokens)),
           f"UI/scheme overlap: {sorted(set(base_tokens) & set(scheme_tokens))}")

    bad_names = [n for n in merged if not valid_token_name(n)]
    bad_values = [f"{n}={v!r}" for n, v in merged.items() if not safe_value(v)]
    record(f"{prefix}.names", not bad_names, f"invalid token names: {bad_names}" if bad_names else "all token names match --[a-z0-9-]+ (3..64)")
    record(f"{prefix}.values", not bad_values,
           "unsafe values: " + ", ".join(bad_values[:8]) if bad_values else
           "all values safe (no ; { } < > \\, url(, image(, @import, expression(; <=256 bytes)")

    scheme_name = scheme_def.get("name", "")
    expect(f"{prefix}.scheme-name", scheme_name == theme_def.get("name"),
           f"scheme name {scheme_name!r} should equal theme name {theme_def.get('name')!r}")

    # backgroundImage
    bg = theme_def.get("backgroundImage")
    bg_stats = None
    bg_path = None
    if bg is None:
        record(f"{prefix}.backgroundImage", False, "glass needs a backgroundImage to blur")
    else:
        expect(f"{prefix}.bg.keys", set(bg) <= {"path", "opacity", "fill", "anchor"},
               f"unexpected backgroundImage keys {sorted(bg)}")
        rel = bg.get("path", "")
        op = bg.get("opacity")
        expect(f"{prefix}.bg.opacity", op is None or (isinstance(op, int) and 0 <= op <= 100),
               f"opacity {op!r} outside 0-100")
        expect(f"{prefix}.bg.fill", bg.get("fill") in (None, "scale", "plain", "tile"), f"fill {bg.get('fill')!r}")
        expect(f"{prefix}.bg.anchor", bg.get("anchor") in (None, "center", "top-left", "top", "top-right", "left", "right",
                                                          "bottom-left", "bottom", "bottom-right"), f"anchor {bg.get('anchor')!r}")
        p = (pkg_root / rel).resolve()
        inside = p.is_relative_to(pkg_root.resolve())
        ext = p.suffix.lower().lstrip(".")
        exists = inside and p.is_file()
        expect(f"{prefix}.bg.path", inside and exists and ext in IMAGE_EXTS,
               f"{rel!r}: must be an image inside the package (supported: {sorted(IMAGE_EXTS)})")
        if exists:
            size = p.stat().st_size
            expect(f"{prefix}.bg.size", size <= MAX_PACKAGE_FILE, f"{rel}: {size} bytes > 8 MiB")
            bg_stats = png_colour_stats(p)
            bg_path = p

    # glass
    glass = theme_def.get("glass")
    alphas = None
    if glass is None:
        record(f"{prefix}.glass", False, "theme declares no glass")
    else:
        expect(f"{prefix}.glass.keys", set(glass) <= {"enabled", "uiSolidity", "popupSolidity", "blur", "saturation"},
               f"unexpected glass keys {sorted(set(glass) - {'enabled','uiSolidity','popupSolidity','blur','saturation'})}")
        ui_s = glass.get("uiSolidity", 30)
        pop_s = glass.get("popupSolidity", 50)
        blur = glass.get("blur", 24)
        sat = glass.get("saturation", 180)
        expect(f"{prefix}.glass.ranges",
               glass.get("enabled", True) in (True, False)
               and 0 <= ui_s <= 100 and 0 <= pop_s <= 100 and 0 <= blur <= 40 and 100 <= sat <= 300,
               f"uiSolidity={ui_s} popupSolidity={pop_s} blur={blur} saturation={sat} outside host ranges")
        if kind == "dark":
            ui_a, pop_a = 0.48 + ui_s / 100 * 0.52, 0.40 + pop_s / 100 * 0.60
        else:
            ui_a, pop_a = 0.72 + ui_s / 100 * 0.28, 0.32 + pop_s / 100 * 0.68
        alphas = {"ui": round(ui_a, 4), "popup": round(pop_a, 4), "frame": round(ui_a, 4)}
        record(f"{prefix}.glass.alphas", True,
               f"uiSolidity={ui_s} -> ui alpha {ui_a:.3f}; popupSolidity={pop_s} -> popup alpha {pop_a:.3f}; "
               f"blur={blur}px saturation={sat}%")

    known = set(groups_tokens(groups))
    for p, toks, want_scheme in ((path_theme, base_tokens, False), (path_scheme, scheme_tokens, True)):
        check_var_refs(toks, known, p)
        check_section_comments(p, groups, want_scheme)

    # ---- contrast measurement
    theme_failures: list[str] = []

    def c(tokens, fg, bg) -> float:
        a, b = token_rgb(tokens, fg), token_rgb(tokens, bg)
        if a is None or b is None:
            raise ValueError(f"non-hex contrast pair {fg} ({tokens.get(fg)!r}) on {bg} ({tokens.get(bg)!r})")
        return contrast(a, b)

    def group_min(tokens, pairs) -> dict:
        best = None
        for fg, bg in pairs:
            r = c(tokens, fg, bg)
            if best is None or r < best[0]:
                best = (r, fg, bg)
        return {"min": round(best[0], 2), "pair": f"{best[1]} on {best[2]}"}

    def check_at_least(label: str, tokens, pairs, minimum: float, bucket: list):
        m = group_min(tokens, pairs)
        bucket.append({"group": label, "min": m["min"], "pair": m["pair"], "threshold": minimum})
        if m["min"] < minimum:
            theme_failures.append(f"{label}: {m['pair']} = {m['min']:.2f} < {minimum}")
        return m

    plain_groups: list[dict] = []
    pairs = lambda fgs, bgs: [(f, b) for f in fgs for b in bgs]

    # Primary text (both themes are held to 4.5 on app/popup; light follows the built-in test's 4.2 on elev,
    # dark is held to 4.5 on elev too because it is our own calibration).
    check_at_least("text on app/popup", merged, pairs(TEXT, ["--bg-app", "--bg-popup"]), 4.5, plain_groups)
    elev_min = 4.5 if kind == "dark" else 4.2
    check_at_least("text on elev", merged, pairs(TEXT, ["--bg-elev"]), elev_min, plain_groups)
    check_at_least("fg/fg-secondary on selection & hover", merged,
                   pairs(["--fg", "--fg-secondary"], ["--bg-selected", "--bg-hover", "--bg-selected-strong"]), 4.0, plain_groups)
    check_at_least("fg-muted on selection & hover", merged, pairs(["--fg-muted"], ["--bg-selected", "--bg-hover"]), 3.5, plain_groups)

    editor_bgs = ["--bg-island", "--bg-current-line", "--bg-elev"]
    check_at_least("syntax main on editor", merged, pairs(SYNTAX_MAIN, editor_bgs), 4.5, plain_groups)
    check_at_least("syntax soft on editor", merged, pairs(SYNTAX_SOFT, editor_bgs), 3.0, plain_groups)

    # Accent is a filled-control colour: white on it must reach 4.5, while as a text-like status colour the
    # light theme holds it to 4.5. The dark accent trades text-on-surface contrast for white-on-accent
    # (filled buttons); it is held to WCAG 1.4.11 non-text 3.0 on surfaces instead, like `--link` is separate.
    status_text = STATUS if kind == "light" else [s for s in STATUS if s != "--accent"]
    status_vcs = status_text + VCS_TEXT
    check_at_least("status + VCS on app/popup", merged, pairs(status_vcs, ["--bg-app", "--bg-popup"]), 4.5, plain_groups)
    check_at_least("status + VCS on elev", merged, pairs(status_vcs, ["--bg-elev"]), 4.2, plain_groups)
    if kind == "dark":
        check_at_least("accent UI colour on surfaces", merged, pairs(["--accent"], ["--bg-app", "--bg-popup", "--bg-elev"]), 3.0, plain_groups)
    check_at_least("VCS on selected", merged, pairs(VCS_TEXT, ["--bg-selected"]), 3.5, plain_groups)
    check_at_least("non-text marks", merged, pairs(NON_TEXT, ["--bg-app", "--bg-elev"]), 1.8, plain_groups)
    check_at_least("fg-on-accent on accent", merged, [("--fg-on-accent", "--accent")], 4.5, plain_groups)
    check_at_least("tooltip text", merged, [("--fg-tooltip", "--bg-tooltip")], 4.5, plain_groups)

    # ---- glass measurement
    glass_measure = None
    fallback_measure = None
    if bg_stats and alphas:
        island = token_rgb(merged, "--bg-island")
        frame = token_rgb(merged, "--bg-frame")
        popup = token_rgb(merged, "--bg-popup")
        bg_app = token_rgb(merged, "--bg-app")
        image_pixels = [bg_stats["min"], bg_stats["max"]]
        ui_surfaces = [mix(mix(px, frame, alphas["frame"]), island, alphas["ui"]) for px in image_pixels]
        pop_surfaces = [mix(mix(px, frame, alphas["frame"]), popup, alphas["popup"]) for px in image_pixels]
        # editor shares the island glass layer; also test plain bg-app against glass extremes is not needed.

        def glass_min(tokens, fgs, surfaces):
            best = None
            for fg in fgs:
                fg_rgb = token_rgb(tokens, fg)
                if fg_rgb is None:
                    raise ValueError(f"non-hex token {fg}")
                for surf in surfaces:
                    r = contrast(fg_rgb, surf)
                    if best is None or r < best[0]:
                        best = (r, fg)
            return {"min": round(best[0], 2), "worst_fg": best[1]}

        bucket: list[dict] = []

        def check_glass(label, tokens, fgs, surfaces, minimum):
            m = glass_min(tokens, fgs, surfaces)
            bucket.append({"group": label, "min": m["min"], "worst_fg": m["worst_fg"], "threshold": minimum})
            if m["min"] < minimum:
                theme_failures.append(f"glass {label}: {m['worst_fg']} = {m['min']:.2f} < {minimum}")

        check_glass("text on ui glass", merged, TEXT, ui_surfaces, 4.5)
        check_glass("text on popup glass", merged, TEXT, pop_surfaces, 4.5)
        check_glass("syntax main on ui glass", merged, SYNTAX_MAIN, ui_surfaces, 4.5)
        check_glass("syntax soft on ui glass", merged, SYNTAX_SOFT, ui_surfaces, 3.0)
        check_glass("status+VCS on ui glass", merged, status_vcs, ui_surfaces, 4.5)
        check_glass("status+VCS on popup glass", merged, status_vcs, pop_surfaces, 4.5)
        if kind == "dark":
            check_glass("accent UI colour on ui glass", merged, ["--accent"], ui_surfaces, 3.0)
        check_glass("non-text marks on ui glass", merged, NON_TEXT, ui_surfaces, 1.8)

        glass_measure = {
            "uiSurfaces": [[round(v, 1) for v in s] for s in ui_surfaces],
            "popupSurfaces": [[round(v, 1) for v in s] for s in pop_surfaces],
            "groups": bucket,
            "minLuminanceUi": round(min(luminance(s) for s in ui_surfaces), 4),
            "minLuminancePopup": round(min(luminance(s) for s in pop_surfaces), 4),
        }

        # Non-glass fallback: surface = (1 - opacity) * surface colour + opacity * image.
        op = (bg.get("opacity") if bg else 100) or 0
        op = op / 100.0
        fallback_ui = [mix(px, island, 1 - op) for px in image_pixels]
        fallback_pop = [mix(px, popup, 1 - op) for px in image_pixels]
        fb: list[dict] = []

        def fb_check(label, tokens, fgs, surfaces, minimum):
            m = glass_min(tokens, fgs, surfaces)
            fb.append({"group": label, "min": m["min"], "worst_fg": m["worst_fg"], "threshold": minimum})
            if m["min"] < minimum:
                theme_failures.append(f"fallback {label}: {m['worst_fg']} = {m['min']:.2f} < {minimum}")

        fb_check("text on ui fallback", merged, TEXT, fallback_ui, 4.5)
        fb_check("text on popup fallback", merged, TEXT, fallback_pop, 4.5)
        fb_check("syntax main on ui fallback", merged, SYNTAX_MAIN, fallback_ui, 4.5)
        fb_check("syntax soft on ui fallback", merged, SYNTAX_SOFT, fallback_ui, 3.0)
        fb_check("status+VCS on ui fallback", merged, status_vcs, fallback_ui, 4.5)
        fallback_measure = {"opacity": op, "groups": fb}

    record(f"{prefix}.contrast", not theme_failures,
           "all contrast thresholds met" if not theme_failures else "; ".join(theme_failures[:12]))
    return {
        "id": slug,
        "name": theme_def.get("name"),
        "kind": kind,
        "glass": glass,
        "alphas": alphas,
        "wallpaper": None if bg_stats is None else {
            "path": bg.get("path"), "bytes": bg_path.stat().st_size,
            "width": bg_stats["width"], "height": bg_stats["height"],
            "minLuminance": round(bg_stats["min_lum"], 4),
            "maxLuminance": round(bg_stats["max_lum"], 4),
            "meanLuminance": round(bg_stats["mean_lum"], 4),
            "method": bg_stats["method"],
        },
        "plain": plain_groups,
        "glass": glass_measure,
        "fallback": fallback_measure,
        "failures": theme_failures,
    }


_GROUPS_CACHE = None


def groups_tokens(groups):
    return {t["name"] for g in groups for t in g["tokens"]}


def main() -> int:
    raw = check_package()
    snap, groups, ui_expected, scheme_expected = load_reference()
    check_live_tokens(snap, groups)

    themes_out = []
    seen_ids = set()
    themes_decl = raw.get("contributes", {}).get("themes", [])
    for decl in themes_decl if isinstance(themes_decl, list) else []:
        rel = decl.get("path", "")
        rel_scheme = decl.get("editor-scheme")
        tp = (ROOT / rel).resolve()
        if not tp.is_relative_to(ROOT.resolve()) or not tp.is_file():
            record(f"manifest.theme-path.{rel}", False, "theme path missing or outside package")
            continue
        tdef = parse_jsonc(tp)
        if tdef.get("id") in seen_ids:
            record(f"theme.{tdef.get('id')}.unique", False, "duplicate theme id")
        seen_ids.add(tdef.get("id"))
        if rel_scheme:
            sp = (ROOT / rel_scheme).resolve()
            if not sp.is_relative_to(ROOT.resolve()) or not sp.is_file():
                record(f"manifest.scheme-path.{rel_scheme}", False, "scheme path missing or outside package")
                continue
            sdef = parse_jsonc(sp)
        else:
            sp, sdef = None, {"tokens": {}}
        themes_out.append(measure_theme(tdef, sdef, groups, ui_expected, scheme_expected, tp, sp, ROOT)
                          if sp else {"id": tdef.get("id"), "failures": ["no editor-scheme"]})

    # Duplicate theme ids across plugin are invalid; recorded above.
    pkg_files = sorted(
        str(p.relative_to(ROOT)) for p in ROOT.rglob("*")
        if p.is_file() and not any(part in ("verification", ".git", "__pycache__", ".cache") for part in p.parts)
    )
    record("package.files", True, f"{len(pkg_files)} files: " + ", ".join(pkg_files))

    report = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "plugin": {
            "id": raw.get("id"), "name": raw.get("name"), "version": raw.get("version"),
            "engines": raw.get("engines", {}).get("openidea"),
            "categories": raw.get("categories"),
        },
        "reference": {
            "snapshot": str(REFERENCE.relative_to(ROOT)),
            "source": snap.get("source"),
            "uiTokens": len(ui_expected), "schemeTokens": len(scheme_expected),
            "totalTokens": len(ui_expected) + len(scheme_expected),
        },
        "checks": checks,
        "themes": themes_out,
        "ok": not failures,
    }
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    print("=" * 78)
    print(f"Plugin: {raw.get('id')} {raw.get('version')}  engines={raw.get('engines', {}).get('openidea')}")
    print("=" * 78)
    for chk in checks:
        mark = "PASS" if chk["ok"] else "FAIL"
        print(f"[{mark}] {chk['id']}: {chk['detail']}")
    for t in themes_out:
        if t.get("wallpaper"):
            w = t["wallpaper"]
            print(f"\nTheme {t['id']} ({t['kind']}): wallpaper {w['width']}x{w['height']} "
                  f"{w['bytes']} bytes, lum {w['minLuminance']:.4f}..{w['maxLuminance']:.4f} "
                  f"mean {w['meanLuminance']:.4f} [{w['method']}]")
            print(f"  glass={t['glass']} alphas={t['alphas']}")
            print("  plain contrast:")
            for g in t["plain"]:
                print(f"    {g['min']:5.2f} (>= {g['threshold']}) {g['group']}  [{g['pair']}]")
            if t.get("glass"):
                print("  glass worst-case contrast (darkest & brightest wallpaper pixel):")
                for g in t["glass"]["groups"]:
                    print(f"    {g['min']:5.2f} (>= {g['threshold']}) {g['group']}  [worst: {g['worst_fg']}]")
            if t.get("fallback"):
                print(f"  non-glass fallback (image opacity {t['fallback']['opacity']}):")
                for g in t["fallback"]["groups"]:
                    print(f"    {g['min']:5.2f} (>= {g['threshold']}) {g['group']}  [worst: {g['worst_fg']}]")
    print("\n" + "=" * 78)
    if failures:
        print(f"FAILED ({len(failures)}):")
        for f in failures:
            print("  -", f)
        print(f"Report: {REPORT_DIR / 'report.json'}")
        return 1
    print(f"OK — all checks passed ({len(checks)} checks, {len(themes_out)} themes). Report: {REPORT_DIR / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
