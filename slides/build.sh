#!/bin/sh
# Build the video deck: figures, then slides.pdf, then one 1920x1080 PNG per slide in png/.
#     sh slides/build.sh
set -e
cd "$(dirname "$0")/.."
experiments/rl_cooperation/.venv/bin/python slides/make_slide_figures.py
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless --no-pdf-header-footer \
    --virtual-time-budget=10000 --print-to-pdf=slides/slides.pdf "file://$PWD/slides/slides.html" 2>/dev/null
mkdir -p slides/png
poster/.venv/bin/python - <<'EOF'
import pymupdf
doc = pymupdf.open("slides/slides.pdf")
for i, page in enumerate(doc, 1):
    page.get_pixmap(dpi=144).save(f"slides/png/slide-{i:02d}.png")
print(len(doc), "slides")
EOF
