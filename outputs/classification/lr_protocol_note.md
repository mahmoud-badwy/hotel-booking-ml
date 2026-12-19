# Logistic Regression protocol note

Teammate source found: remote branch origin/classificationm1v2.1.0, commit 4899fe3 by Tasneem Mohamed. Its Logistic Regression code and results remain in that Git branch. No file in that branch was changed by this work.

The teammate branch uses seed 42 and five stratified CV folds, but its saved LR results use 42,439 development rows after dropping zero-guest and zero-night records. This rework preserves all 42,742 development rows in the shared saved split. The teammate branch also uses Country, DepositType, Company and HasCompany, whereas this rework's deployed P1 uses 18 fields and excludes those inputs. It also uses log1p and rare-category handling; this rework uses median, scaling and ordinary one-hot encoding. Therefore the teammate's LR F1 values cannot be put into the main same-protocol table.

Teammate's own saved values (historical context only): LR baseline CV F1 0.4751; LR tuned CV F1 0.6155; LR PCA CV F1 0.6019; LR LDA CV F1 0.6119. These are not used to choose the deployed model in this branch.

The LR rows in outputs/classification/rework/final_results.csv are separately measured same-protocol **reference runs**. They are labeled "reference run, not the user's responsibility, replace with teammate's results". The user's owned model work is DT baseline/tuned, RF baseline/tuned, and DT PCA. The user also owns the shared features, leakage audit, preprocessing, comparison, selection, final evaluation, saved pipeline and GUI integration.

Before a team submission, the teammate can run LR on the same P1 rows and split or the team can agree on one common protocol. Replace the reference LR rows only after that matched run. No search was rerun for this note.
