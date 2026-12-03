#!/usr/bin/env python3
"""Automated full-site quality and link integrity audit for llms_arch."""

import glob
import os
import re
import sys
import xml.etree.ElementTree as ET


def main() -> int:
    errors: list[str] = []

    # 1. Check built HTML for katex-error and broken internal /llms/ links & diagram paths
    html_files = sorted(glob.glob("dist/**/*.html", recursive=True))
    if not html_files:
        errors.append("dist/ has no built HTML files (run pnpm build first)")

    missing_links: list[tuple[str, str]] = []
    katex_errors: list[tuple[str, int]] = []
    for hp in html_files:
        txt = open(hp, encoding="utf-8").read()
        ke = len(re.findall(r"katex-error", txt))
        if ke:
            katex_errors.append((hp, ke))

        for ref in re.findall(r'(?:src|href)="(/llms/[^"#?]+)', txt):
            rel = ref[len("/llms/") :]
            if not rel:
                target = "dist/index.html"
            elif rel.endswith("/"):
                target = os.path.join("dist", rel, "index.html")
            else:
                target = os.path.join("dist", rel)
                if not os.path.exists(target) and os.path.exists(target + "/index.html"):
                    target = target + "/index.html"
            if not os.path.exists(target):
                missing_links.append((hp, ref))

    if katex_errors:
        errors.append(f"katex-error found in {len(katex_errors)} pages: {katex_errors[:5]}")
    if missing_links:
        errors.append(f"Broken internal /llms/ links ({len(missing_links)}): {missing_links[:10]}")

    # 2. Check all SVGs under public/diagrams/**/*.svg are valid XML
    svgs = sorted(glob.glob("public/diagrams/**/*.svg", recursive=True))
    bad_svgs: list[tuple[str, str]] = []
    for sp in svgs:
        try:
            ET.parse(sp)
        except Exception as exc:
            bad_svgs.append((sp, str(exc)))
    if bad_svgs:
        errors.append(f"Invalid SVG XML: {bad_svgs}")

    # 3. Check all Markdown pages under src/content/docs/
    mds = sorted(glob.glob("src/content/docs/**/*.md", recursive=True))
    bad_math_inline: list[str] = []
    bad_dd: list[tuple[str, int]] = []
    for mp in mds:
        txt = open(mp, encoding="utf-8").read()
        if "math-inline" in txt:
            bad_math_inline.append(mp)
        in_code = False
        for i, line in enumerate(txt.splitlines(), 1):
            if line.strip().startswith("```"):
                in_code = not in_code
                continue
            if not in_code and "$$" in line and line.strip() != "$$":
                bad_dd.append((mp, i))
    if bad_math_inline:
        errors.append(f"<code class='math-inline'> found in: {bad_math_inline}")
    if bad_dd:
        errors.append(f"Non-standalone $$ blocks found: {bad_dd[:10]}")

    # 4. Verify all 14 topic pages have sections ## 1. through ## 11.
    topic_mds = sorted(glob.glob("src/content/docs/topics/**/*.md", recursive=True))
    bad_topics: list[tuple[str, list[str]]] = []
    for tp in topic_mds:
        secs = re.findall(r"^## (\d+)\.", open(tp, encoding="utf-8").read(), re.M)
        if secs != [str(i) for i in range(1, 12)]:
            bad_topics.append((tp, secs))
    if len(topic_mds) != 14:
        errors.append(f"Expected 14 topic pages, found {len(topic_mds)}")
    if bad_topics:
        errors.append(f"Topics missing 1..11 structure: {bad_topics}")

    # 5. Check for accidental secret / API key leaks
    secret_pat = re.compile(r"(?:sk-[A-Za-z0-9]{24,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})")
    secret_hits: list[str] = []
    for fp in mds + svgs + glob.glob("docs/*.md") + ["src/content/docs/index.mdx"]:
        if os.path.exists(fp) and secret_pat.search(open(fp, encoding="utf-8", errors="ignore").read()):
            secret_hits.append(fp)
    if secret_hits:
        errors.append(f"Potential secret tokens detected in: {secret_hits}")

    print(
        f"Audit summary: html={len(html_files)}, mds={len(mds)}, topics={len(topic_mds)}, "
        f"svgs={len(svgs)}, katex_errs={len(katex_errors)}, broken_links={len(missing_links)}, "
        f"math_inline={len(bad_math_inline)}, bad_dd={len(bad_dd)}, bad_topics={len(bad_topics)}, "
        f"secrets={len(secret_hits)}"
    )
    if errors:
        for err in errors:
            print("AUDIT FAIL:", err, file=sys.stderr)
        return 1
    print("AUDIT PASSED: 0 errors across all checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
