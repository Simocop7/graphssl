#!/bin/bash
# E12: fetch the official code of the papers at the commits read on 2026-12-09.
# The sources stay out of the repository (git-ignored): AFGRL has no license (DGI and GraphMAE:
# MIT, CCA-SSG: Apache-2.0); they are fetched at fixed commits instead of copied.
set -euo pipefail
dest=${1:-benchmarks/paper/e12/official_src}
mkdir -p "$dest"
while read -r name repo sha; do
  if [ ! -d "$dest/$name/.git" ]; then
    git clone -q "https://github.com/$repo" "$dest/$name"
  fi
  git -C "$dest/$name" checkout -q "$sha"
  echo "$name $repo $(git -C "$dest/$name" rev-parse HEAD)"
done <<LIST
DGI PetarV-/DGI 61baf67d7052905c77bdeb28c22926f04e182362
GraphMAE THUDM/GraphMAE b14f080c919257b495e3cb6474286d5252d6a635
CCA-SSG hengruizhang98/CCA-SSG ce5b2c0ad4f05811008559f66e5e114dbd71a82b
AFGRL Namkyeong/AFGRL 95095f4c18a54e2bda3f8a85d5e42fb9a4ce74e7
LIST
