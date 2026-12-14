# GitHub handoff (publication NOT performed)

The fully extracted package is in:
`/data/shared-claus/MG1_NCA_Reproduction_20261214`.
Adjacent release files are in:
`/data/shared-claus/MG1_NCA_Reproduction_20261214_release`.

1. Read PUBLICATION_CHECKLIST.md and README.md. Confirm the intended GitHub account
   and owner/repository with Patrick; resolve license and public-release permissions.
2. Verify SHA256SUMS in the release directory and run `python reproduce.py verify`.
   Read the actual machine checks under `validation/`.
3. Extract `MG1_Code_20261214.tar.gz` into a NEW Git working folder. Do not initialize
   Git in a private source project, in `/data/shared-claus`, or in the full 4GB tree.
   The code archive deliberately excludes numerical binary data and large files.
4. With the GitHub CLI authenticated to the approved account, create a **private**
   repository initially. The following illustrates the commands; replace OWNER/REPO:

```bash
git init
git add .
git commit -m "Add NCA morphogenesis reproduction package"
gh auth status
gh repo create OWNER/REPO --private --source=. --remote=origin --push
gh release create reproduction-20261214 --repo OWNER/REPO \
  --title "Paper reproduction snapshot, 2026-12-14" \
  --notes-file RELEASE_NOTES.md \
  /data/shared-claus/MG1_NCA_Reproduction_20261214_release/MG1_Code_20261214.tar.gz \
  /data/shared-claus/MG1_NCA_Reproduction_20261214_release/MG1_Data_*.tar.gz \
  /data/shared-claus/MG1_NCA_Reproduction_20261214_release/SHA256SUMS
```

5. Test a clean clone plus download/extraction of ALL data archives in the repo root.
   `python reproduce.py verify`, `smoke`, and the documented figure replay must work.
   Store manuscript and selected model/data provenance. Do not commit the data tarballs
   or original private project folders; no Git LFS is needed for this layout.
6. Only after Patrick/author approval, set the requested visibility, add the approved
   license and repository metadata, and record the real URL/commit/release. Do not
   invent a DOI, GitHub owner, or final publication citation.

The commands above are instructions for a later explicitly authorized upload, not a
request for this packaging session to publish. Never copy SSH keys or credentials.
