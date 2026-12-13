#!/usr/bin/env bash
# Build the web app and publish app/dist to the gh-pages branch of a GitHub repository.
# Usage: scripts/deploy_pages.sh <git-remote-url>
set -euo pipefail

remote="${1:?usage: deploy_pages.sh <git-remote-url>}"
here="$(cd "$(dirname "$0")/.." && pwd)"

(cd "$here/app" && bun install --frozen-lockfile && bun run test && bun run build)

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cp -R "$here/app/dist/." "$work/"
touch "$work/.nojekyll"
cd "$work"
git init -q -b gh-pages
git add -A
git -c user.name="RightReason deploy" -c user.email="deploy@users.noreply.github.com" commit -qm "Deploy RightReason web app"
git push -qf "$remote" gh-pages
echo "pushed $(git rev-parse --short HEAD) to gh-pages"
