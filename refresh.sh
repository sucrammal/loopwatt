#!/usr/bin/env bash
# Re-render the site's assets from the paper's own figures, so the page cannot drift
# from the PDF. Run after analysis/make_figures.py changes anything.
set -euo pipefail
PAPER="${PAPER:-$HOME/Hacks/LoopWatt-documentation/final-paper}"
cd "$(dirname "$0")"
[ -d "$PAPER/figs" ] || { echo "no $PAPER/figs -- set PAPER=<path to final-paper>" >&2; exit 1; }

for pdf in "$PAPER"/figs/*.pdf; do
  gs -q -dNOPAUSE -dBATCH -sDEVICE=pngalpha -r200 -dTextAlphaBits=4 -dGraphicsAlphaBits=4 \
     -sOutputFile="assets/$(basename "${pdf%.pdf}").png" "$pdf"
done
cp "$PAPER"/figs/task_*.png assets/
cp "$PAPER"/main.pdf assets/loopwatt_paper.pdf

# The banner names a build date; a refresh that leaves it stale is worse than none.
sed -i '' "s|Last built [0-9]* [A-Za-z]* [0-9]*\.|Last built $(date '+%-d %B %Y').|" index.html
echo "refreshed from $PAPER; review, then: git commit -am 'site: refresh figures' && git push"
