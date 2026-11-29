#!/bin/bash
J="${COOKIE_JAR:-${TMPDIR:-/tmp}/reachy_panel_jar}"
CODE=$(curl -s -m 30 -b $J -w "%{http_code}" "http://127.0.0.1:8080$1" -o "$2.tmp")
python3 -c "import sys,json;print(json.dumps(json.load(open(sys.argv[1])),indent=1,sort_keys=True))" "$2.tmp" > "$2"; rm -f "$2.tmp"
echo "HTTP $CODE"
