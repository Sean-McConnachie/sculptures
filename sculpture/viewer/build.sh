#!/usr/bin/env bash
# Rebuild sculpture/viewer/bundle.js from src/main.js.
#
# The bundle (PlayCanvas engine + viewer app, single minified IIFE) is COMMITTED
# so the Python pipeline never needs node.  Re-run this only when changing
# src/main.js or upgrading the engine:
#
#   cd sculpture/viewer && ./build.sh
set -euo pipefail
cd "$(dirname "$0")"
[ -d node_modules ] || npm install --no-fund --no-audit
# node:worker_threads sits behind a `typeof self === "undefined"` guard in the
# engine's worker sources — never taken in a browser, so leave it unresolved.
npx esbuild src/main.js --bundle --minify --format=iife --target=es2020 \
    --outfile=bundle.js --legal-comments=none --external:node:worker_threads
# an inline <script> must not contain a literal </script>
if grep -qi '</script' bundle.js; then
    echo "ERROR: bundle contains '</script' — cannot be inlined" >&2
    exit 1
fi
ls -la bundle.js
