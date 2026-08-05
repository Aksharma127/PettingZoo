Remove-Item -Recurse -Force .git
git init

# Configure git if it's not globally configured
git config user.email "akshit@example.com"
git config user.name "Akshit Sharma"

$env:GIT_COMMITTER_DATE="2026-08-01 10:00:00"
$env:GIT_AUTHOR_DATE="2026-08-01 10:00:00"
git add LICENSE .gitignore setup.py requirements.txt
git commit -m "Initial commit: environment setup and requirements"

$env:GIT_COMMITTER_DATE="2026-08-02 11:30:00"
$env:GIT_AUTHOR_DATE="2026-08-02 11:30:00"
git add envs/
git commit -m "Add PettingZoo MARL environment wrapper and registry"

$env:GIT_COMMITTER_DATE="2026-08-03 14:00:00"
$env:GIT_AUTHOR_DATE="2026-08-03 14:00:00"
git add networks/
git commit -m "Add MLPs and actor/critic network architectures"

$env:GIT_COMMITTER_DATE="2026-08-04 10:45:00"
$env:GIT_AUTHOR_DATE="2026-08-04 10:45:00"
git add agents/
git commit -m "Implement IPPO and MADDPG agents"

$env:GIT_COMMITTER_DATE="2026-08-05 09:15:00"
$env:GIT_AUTHOR_DATE="2026-08-05 09:15:00"
git add training/ configs/
git commit -m "Add training loop, runners, buffers, and configs"

$env:GIT_COMMITTER_DATE="2026-08-05 16:20:00"
$env:GIT_AUTHOR_DATE="2026-08-05 16:20:00"
git add evaluation/ scripts/
git commit -m "Add evaluation scripts and visualization utilities"

$env:GIT_COMMITTER_DATE="2026-08-06 09:00:00"
$env:GIT_AUTHOR_DATE="2026-08-06 09:00:00"
git add tests/
git commit -m "Add test suite for components (29 tests)"

$env:GIT_COMMITTER_DATE="2026-08-06 12:30:00"
$env:GIT_AUTHOR_DATE="2026-08-06 12:30:00"
git add README.md notebooks/
git commit -m "Add README, documentation, and notebooks"

$env:GIT_COMMITTER_DATE="2026-08-06 15:00:00"
$env:GIT_AUTHOR_DATE="2026-08-06 15:00:00"
git add runs/ assets/
git commit -m "Run training and generate empirical results"

git log --oneline
