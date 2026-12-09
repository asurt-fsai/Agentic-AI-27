## added_demo.py: draft_ready

# Merge Conflict Patch Draft — `added_demo.py`

> **Level 1 (`AutonomyLevel.PROPOSE` — T096):** Draft resolution for author approval only. Never applied, committed, merged, or pushed automatically.

- **Status:** `draft_ready`
- **Approval fingerprint:** `86b3a2b2bf576bd5`
- **Verification passed:** `True`

## Hunk Resolutions
- Hunk #1 (`both_added`, `resolved`, strategy=`deterministic_combine_disjoint_additions`, confidence=`medium`): Both branches added disjoint lines at an empty base; combined both.

## Proposed Unified Diff
```diff
--- a/added_demo.py
+++ b/added_demo.py
@@ -1,14 +1,10 @@
 def a():
     return 1
-<<<<<<< HEAD
 
 
 def from_a():
     return "a"
-||||||| 19bf379
-=======
 
 
 def from_b():
     return "b"
->>>>>>> side-b
```

## ambiguous_demo.py: needs_manual_resolution

# Merge Conflict Patch Draft — `ambiguous_demo.py`

> **Level 1 (`AutonomyLevel.PROPOSE` — T096):** Draft resolution for author approval only. Never applied, committed, merged, or pushed automatically.

- **Status:** `needs_manual_resolution`
- **Approval fingerprint:** `f3d6cf96796f325a`
- **Verification passed:** `False`

## Warnings
- Hunk #1 (L2-L8) requires manual resolution: Ambiguous `same_region_edit` conflict requires author decision (no model attached).
- Proposed draft failed syntax check (Line 4: invalid decimal literal); manual resolution required.

## Hunk Resolutions
- Hunk #1 (`same_region_edit`, `manual_required`, strategy=`manual_required`, confidence=`low`): Ambiguous `same_region_edit` conflict requires author decision (no model attached).

## imports_demo.py: draft_ready

# Merge Conflict Patch Draft — `imports_demo.py`

> **Level 1 (`AutonomyLevel.PROPOSE` — T096):** Draft resolution for author approval only. Never applied, committed, merged, or pushed automatically.

- **Status:** `draft_ready`
- **Approval fingerprint:** `b2316c55ea5a600e`
- **Verification passed:** `True`

## Hunk Resolutions
- Hunk #1 (`import_conflict`, `resolved`, strategy=`deterministic_import_merge`, confidence=`high`): Combined and deduplicated Python imports from both branches.

## Proposed Unified Diff
```diff
--- a/imports_demo.py
+++ b/imports_demo.py
@@ -1,10 +1,6 @@
 import os
-<<<<<<< HEAD
 import sys
-||||||| 19bf379
-=======
 import json
->>>>>>> side-b
 
 
 def f():
```

## spaces_demo.py: draft_ready

# Merge Conflict Patch Draft — `spaces_demo.py`

> **Level 1 (`AutonomyLevel.PROPOSE` — T096):** Draft resolution for author approval only. Never applied, committed, merged, or pushed automatically.

- **Status:** `draft_ready`
- **Approval fingerprint:** `a896cf24dd6a8e73`
- **Verification passed:** `True`

## Hunk Resolutions
- Hunk #1 (`whitespace_only`, `resolved`, strategy=`deterministic_whitespace`, confidence=`high`): Both sides are token-identical; kept ours formatting.

## Proposed Unified Diff
```diff
--- a/spaces_demo.py
+++ b/spaces_demo.py
@@ -1,8 +1 @@
-<<<<<<< HEAD
 value = 1  
-||||||| 19bf379
-value = 1
-=======
-value = 1
-
->>>>>>> side-b
```


Nothing was changed: no file was written, staged or committed. This is a draft for the author to read and approve.
