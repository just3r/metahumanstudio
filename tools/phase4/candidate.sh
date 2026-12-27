#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
node_modules/.bin/esbuild frontend/main.js --bundle --format=esm --minify --outfile=.candidate/static/app.js
