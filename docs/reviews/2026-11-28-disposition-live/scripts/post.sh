#!/bin/bash
# usage: post.sh PATH BODYFILE OUTFILE   (POST with Origin + session cookie; pretty-prints JSON body to OUTFILE)
J="${COOKIE_JAR:-${TMPDIR:-/tmp}/reachy_panel_jar}"
CODE=$(curl -s -m 60 -b $J -H "Origin: http://127.0.0.1:8080" -H "Content-Type: application/json" \
  -w "%{http_code}" -X POST --data @"$2" "http://127.0.0.1:8080$1" -o "$3.tmp")
python3 -c "import sys,json;print(json.dumps(json.load(open(sys.argv[1])),indent=1,sort_keys=True))" "$3.tmp" > "$3"; rm -f "$3.tmp"
echo "HTTP $CODE"
