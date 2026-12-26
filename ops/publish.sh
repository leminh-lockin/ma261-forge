#!/bin/bash
# Publishes a clean copy of the committed project. Book pictures, exams, transcripts, progress and home paths stay here.
set -e; cd "$(dirname "$0")/.."; REPO=${1:-leminh-lockin/ma261-forge}; P=state/public
[ -d $P/.git ] || { rm -rf $P; gh repo view "$REPO" >/dev/null 2>&1 && git clone -q "https://github.com/$REPO.git" $P || git init -q -b main $P; }
find $P -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
git archive HEAD | tar -x -C $P --exclude='data/*' --exclude='content/solve_in' --exclude='content/papers_all.json' --exclude='PREFLIGHT_REPORT.md' --exclude='*.pdf' --exclude='*.png'
cd $P; grep -rIlF "$HOME" . --exclude-dir=.git | xargs -r sed -i "s|$HOME|~|g"
sed -i 's/ Tài liệu của bạn là MA 16200, nên hãy hỏi advisor xem MA 16200 có được chấp nhận không\.//' START_HERE.md
if find . -path ./.git -prune -o -type f \( -name '*.pdf' -o -name '*.png' -o -name '*.db' -o -name '*.mp4' \) -print | grep -q . || grep -rIqiE '@gmail\.com|gh[po]_[A-Za-z0-9]{20}|sk-[A-Za-z0-9-]{20}|BEGIN [A-Z ]*PRIVATE KEY' . --exclude-dir=.git --exclude=publish.sh; then echo "Private material found, nothing published."; exit 1; fi
git add -A; git diff --cached --quiet || git commit -qm "${MSG:-Update MA261 Forge}"
[ "$DRY" = 1 ] && { echo "Prepared in $P"; exit 0; }
git remote get-url origin >/dev/null 2>&1 && git push -q -u origin main || gh repo create "$REPO" --public --source . --remote origin --push --description "Offline adaptive trainer for Calculus III: original question families, spaced review, mock exams"
echo "Published: https://github.com/$REPO"
