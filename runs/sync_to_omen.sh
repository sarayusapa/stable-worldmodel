#!/bin/zsh
# Mirror the Mac's project data to omen (shared with a collaborator). Never deletes anything on omen;
# files newer on omen are kept (--update); any omen file that does get replaced is first moved to
# ~/sarayu/stable-worldmodel/sync_backup/<timestamp>/ (--backup-dir). Retries until each part succeeds.
# Small parts first: code, notes, paper, results/logs; then features; then the pod checkpoints.
cd "$(dirname $0)/.."
R=sra@10.140.40.101:sarayu/stable-worldmodel
TS=$(date +%Y%m%d_%H%M%S)
OPTS=(-a --update --partial --timeout=60 --backup --backup-dir=sync_backup/$TS
      -e "ssh -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3"
      --exclude .DS_Store --exclude __pycache__ --exclude '*.tmp')
part(){  # part <local path> [remote subdir]
  local src=$1 dst=${2:-}
  for try in {1..30}; do
    rsync $OPTS "$src" "$R/$dst" && { echo "[sync] $src ok"; return 0; }
    echo "[sync] $src failed (try $try), retrying in 30 s"; sleep 30
  done
  echo "[sync] $src GAVE UP"; return 1
}
part scripts/ scripts/
part runs/ runs/
part notes/ notes/
part paper/ paper/
part "Figure Design Guide for a Paper on Unread Physics in Video World Models.md"
part docs/ docs/
part feats/ feats/
part ckpt_omen/ ckpt_omen/
part ckpt_pod/ ckpt_pod/
echo "[sync] all parts done ($TS); replaced omen files, if any, are in sync_backup/$TS on omen"
