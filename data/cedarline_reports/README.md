# Cedarline Reports demo kit

Cedarline Reports is a fictional software product used to demonstrate Support Reply Checker. Everything in this kit was written for the demo. The product manages saved reports, downloads, schedules, and access by role and plan.

## What's included

| Location | Contents |
|---|---|
| `sources/articles/` | 20 Help Centre topics, each with a v1.8, v1.9, and v2.0 snapshot |
| `sources/release-notes/` | One set of release notes per release |
| `sources/permissions/` | One structured permissions CSV per release |
| `sources/guides/v2.0/cedarline-admin-guide.pdf` | Two selectable-text pages with page-level evidence |
| `manifest.json` | The source inventory and stable evidence IDs |
| `saved_replies.json` | 60 fictional support replies |
| `evaluation/development.json` | 35 labeled cases for building and tuning |
| `evaluation/held_out.json` | 25 labeled cases for the final comparison |
| `evaluation/questions.json` | 8 examples for a future Ask mode |
| `CLAUDE_MILESTONE_2B.md` | The next implementation brief for Claude Code |

## Scenarios to demo

1. In v1.8, the **Download report** action is under **Settings**. In v1.9, it is under **Reports**. The outdated reply should show the two passages and a version-specific correction.
2. In v1.9, a Help Centre article explains where the download button is. The permissions table documents guest **viewing** and leaves guest **downloads** unspecified. A reply that promises guests can download reports needs a review even if its menu path is correct.
3. In v2.0, the CSV adds a row allowing **Pro guests** to download an Excel file for a report explicitly shared with them, and a row denying downloads for **Free guests**. Use the relevant row as evidence. If the plan is unspecified, ask for it or put the case into review.
4. The v2.0 scheduling article and release notes give different instructions to the same audience. The v2.0 audit article and admin PDF also disagree about retention. Both conflicts are deliberate. Show both sources and send the issue to a support lead.
5. The saved-preset article changes its wording while keeping the same visibility rule. The reply stays correct.

## How to use the data

Index the files listed in `manifest.json`. Apply each document's release and effective date. A passage identifies a Markdown heading, a CSV row, or a PDF page. A stable logical key such as `download-report.menu` identifies the same section across releases. A full evidence ID such as `v1.9:download-report.menu` identifies one specific release. When scope is unset, the source metadata leaves that scope unspecified. Treat any condition stated in the actual passages or rows as part of the evidence.

Use saved replies as inputs to the checker. Use the `evaluation/` files only to score the checker. The labels and example answers are held separately from the source passages. Each nested evidence group is a requirement. Within a group, any listed ID can satisfy it. A conflict or plan-dependent answer can require multiple groups. Related context can explain a missing fact. It provides no confirmation of the missing claim.

An `example_corrected_reply` illustrates the facts the draft should convey. Equivalent wording is acceptable. Compare old and new evidence where the old behavior matters. For the retrieval score, report how often the top five hits for the requested release contain a source that settles an evidence requirement. For a multi-source case, also report whether the results cover every required group.

All three release dates and every identifier in the corpus are fictional. The same files can be used for an offline presentation and later to evaluate a live model.
