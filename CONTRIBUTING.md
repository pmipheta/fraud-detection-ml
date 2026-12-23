# Branch and PR workflow

This repository protects main with a pull-request gate. Do not push feature/fix commits directly to main.

## Workflow

~~~powershell
# start from the latest main
git switch main
git pull --ff-only origin main

# create a short-lived branch
git switch -c feat/short-description

# edit, test, and commit
python -m pytest -q
git add .
git commit -m "feat: describe the change"

# push the branch and open a pull request
git push -u origin feat/short-description
gh pr create --base main --title "..." --body "..."
~~~

Wait for the **test** CI check to pass, then squash-merge the PR and delete the branch.

## Rules enforced on main

- Pull request required before merging
- Required CI status check: test
- Branch must be up to date before merge
- Admin enforcement enabled
- Squash merges only; linear history required
- Force pushes and deletions blocked
- Delete head branches automatically

## Suggested branch prefixes

- feat/ — new features
- fix/ — bug fixes
- docs/ — documentation only
- chore/ — maintenance, dependencies, CI
- experiment/ — model/data experiments that may not merge

Branches are safe for experiments; main is the production branch used by Render.
