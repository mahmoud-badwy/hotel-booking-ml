# GitHub branch naming guide

Use this format for model branches:

```text
<model-type>m<model-number>v<major>.<minor>.<patch>
```

For example, `clusterm1v1.0.0` means:

| Part | Meaning |
| --- | --- |
| `cluster` | Model type or task |
| `m1` | Model number 1 within that type |
| `v1.0.0` | Version 1.0.0 of that model |

Use lowercase letters, no spaces, and a unique branch name. Other examples are `clusterm2v1.0.0`, `regressionm1v1.0.0`, and `classificationm1v1.1.0`.

Keep the same model number when improving an existing model. Use a new number for a different model or approach. For the version, increase the first number for a major redesign, the second for a new feature or experiment, and the third for a small correction. A new model starts at `v1.0.0`.

## Create and publish a branch

From the repository directory, start with an up-to-date `main` branch:

```powershell
git switch main
git pull origin main
git switch -c clusterm1v1.0.0
git push -u origin clusterm1v1.0.0
```

Replace the example name with your new branch name. If the branch already exists locally, use `git switch clusterm1v1.0.0` instead of `git switch -c`. After pushing, open a pull request on GitHub to merge the branch into `main`.
