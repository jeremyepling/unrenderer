# Guided screenshot review

The [review home](https://unrenderer-training-review.vercel.app/review/) is the permanent entry point. A round changes its case data, question controls and evidence through JSON. Older rounds keep their own links and browser drafts.

Static experiment reports from other branches may be listed in `experiments/published-reports.json`. Pin a full commit and explicitly list the public HTML, receipt, documentation and image paths under `experiments/<name>/`. The staging script exports those files from Git; it does not copy private run directories or require switching branches. Update the pinned revision when publishing a changed report and verify its homepage and evidence links.

## Add a round

1. Create `rounds/<round-id>/review.json` and put approved images next to it, usually under `images/`. Use stable development frame IDs for the cases and short IDs for each question and choice. Keep evidence on the Vercel site so the user can open it directly.
2. Add the round to `rounds/index.json`. Keep prior entries. Set `defaultRound` to the current round when it should be the first one offered. Keep existing case, question, and choice IDs stable once people have answered them. Make added follow-up questions optional so previously complete cases stay complete.
3. Run `python -m evaluation.guided_review_site` from the repository root. Serve `experiments/` over local HTTP for preview. Check a priority case, its source and comparison images, a saved answer after reload, and the feedback export. Route a case using `/review/?round=<round-id>&case=<case-id>`.
4. Run `python -m evaluation.guided_review_site --stage <fresh-directory>` to prepare the public site. It includes the existing training reports and restores the two legacy vote reports from their pinned Git revision. Use the authenticated Vercel project `unrenderer-training-review`. Verify the project and deployment target before deploying, then check the production round, its images and the older report links.

## Round format

- A catalogue contains `defaultRound` and a `rounds` array of objects with `id`, `title`, and an optional `description`.
- The manifest contains `id`, `title`, `goal`, optional `decision`, optional `sourceRevision`, and `cases`.
- Each case has `id`, `title`, optional `group`, optional `context`, and optional `priority`. Provide `images` with `src`, `alt`, and `label`. `src` is a path relative to the round manifest. Labels distinguish source images, predictions and reference overlays.
- Each case has `questions`. A question has `id`, `prompt`, `type`, and optional `help`. A `choice` question selects one option from `choices`; `multiple` selects several. Each choice has `id` and `label`. A `comment` displays a free-text field. Use `required: false` for optional follow-ups. Keep the priority set first in the case list.

For judgments that depend on a crop, include a `bad-crop` choice for unusable evidence and keep any material or scale uncertainty choice separate. To let reviewers flag issues alongside a substantive answer, use an optional `crop-problems` multiple-choice question. Use `overlapping-block` when another block, such as an overhang, intrudes into the crop. The comment can describe where the overlap appears. An empty selection records no judgment.

Answers save to the current browser. **Export feedback** offers text to paste into chat and a JSON file to attach. In the export, the round identifies the manifest, each case has a progress status, and the question record carries selected option IDs and labels or comment text. Keep any shared response out of public review files. Record which decision the response informs and verify the resulting change on an independent round.
