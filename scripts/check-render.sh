#!/usr/bin/env bash
# Load pages in headless Chrome and fail on browser console errors
# (blocked/missing fonts, failed stylesheets, JS errors like "Plotly is not defined").
#
# Usage:
#   scripts/check-render.sh                       # build fresh site, check every post
#   scripts/check-render.sh http://localhost:1313 # check a running `hugo server`
#   scripts/check-render.sh "" posts/ngu posts/test-time-rl   # only these pages
set -uo pipefail

cd "$(dirname "$0")/.."
BASE="${1:-}"
shift || true
PAGES=("$@")
CHROME="${CHROME:-$(command -v google-chrome || command -v chromium || command -v chromium-browser)}"
# KaTeX is loaded protocol-relative (//cdn...), which becomes http:// on localhost and is
# CORS-blocked there; it works on the https site, so ignore it locally.
IGNORE='katex|renderMathInElement|livereload|favicon'

if [[ -z "$BASE" ]]; then
  TMP=$(mktemp -d)
  trap 'kill $SERVER 2>/dev/null; rm -rf "$TMP"' EXIT
  PORT=18989
  BASE="http://localhost:$PORT"
  hugo -D --quiet -b "$BASE/" -d "$TMP/site" || { echo "hugo build failed"; exit 1; }
  python3 -m http.server "$PORT" -d "$TMP/site" >/dev/null 2>&1 &
  SERVER=$!
  sleep 1
fi
BASE="${BASE%/}"

# Same-origin check: everything the page links should come from BASE.
check_origin() {
  local html="$1" url="$2"
  local foreign
  foreign=$(grep -oE '(href|src)="http://localhost:[0-9]+[^"]*"' <<<"$html" | grep -v "\"$BASE" | sort -u)
  if [[ -n "$foreign" ]]; then
    echo "FAIL $url links to another local server (fonts will be CORS-blocked):"
    sed 's/^/    /' <<<"$foreign" | head -5
    return 1
  fi
}

if [[ ${#PAGES[@]} -eq 0 ]]; then
  mapfile -t PAGES < <(curl -s "$BASE/sitemap.xml" | grep -oE '<loc>[^<]*/posts/[^<]+</loc>' \
    | sed -E 's#<loc>https?://[^/]+/##; s#</loc>##')
fi

fail=0
for page in "${PAGES[@]}"; do
  url="$BASE/${page#/}"
  html=$(curl -s "$url")
  check_origin "$html" "$url" || fail=1
  errors=$("$CHROME" --headless=new --disable-gpu --enable-logging=stderr --v=0 \
      --virtual-time-budget=10000 --dump-dom "$url" 2>&1 >/dev/null \
    | grep 'CONSOLE' | grep -E 'Access to|Failed to load|Uncaught|is not defined|net::ERR' \
    | grep -viE "$IGNORE" | sed -E 's/^.*CONSOLE:[0-9]+\] //' | sort -u)
  if [[ -n "$errors" ]]; then
    echo "FAIL $url"
    sed 's/^/    /' <<<"$errors" | cut -c1-240
    fail=1
  else
    echo "ok   $url"
  fi
done
exit $fail
