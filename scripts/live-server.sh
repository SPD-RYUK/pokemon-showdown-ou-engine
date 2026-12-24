#!/bin/sh
# Run from the repository root with Node 22. The npm distribution uses cluster.setupMaster.
set -eu
node -e 'if (Number(process.versions.node.split(".")[0]) !== 22) { console.error("Use Node 22 for the pinned Showdown server."); process.exit(1) }'
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
cp -R node_modules/pokemon-showdown "$scratch/server"
ln -s "$PWD/node_modules" "$scratch/node_modules"
cd "$scratch/server"
mkdir -p config/chat-plugins logs/repl
cp config/config-example.js config/config.js
cat >> config/config.js <<'CONFIG'

Object.assign(exports, {
  bindaddress: '127.0.0.1',
  noguestsecurity: true,
  nothrottle: true,
  repl: false,
  watchconfig: false,
  reportbattles: false,
});
CONFIG
node pokemon-showdown start --skip-build "${LIVE_SERVER_PORT:-8010}"
