# Working on unrenderer

Use the [project plan](PROJECT_PLAN.md) for the current milestone. Keep capture generation, Minecraft client automation, and native fixture repairs in unrenderer-dataset-creation. Treat its released frames as read-only. Only training and evaluation may access labels. Test prediction with a standalone RGB file and checkpoint.

Use private run directories and family-frozen development manifests. Record code, data, preprocessing, configuration, checkpoint and evaluator revisions for comparisons. Use scripts for per-frame work. Reserve sealed examples for an explicitly scheduled milestone. Publish implementation branches after focused checks.

For training, scoring, and saved-result analysis, use the [training workflow](.agents/skills/unrenderer-training/SKILL.md). Delegate established commands to `training_runner` (GPT-6 Luna, low). Assign interpretation to `training_report_reviewer` (GPT-6.2 Sol, medium). Route a difficult causal or architecture decision to the coordinator or a focused GPT-6.2 Astra high review only when the evidence warrants it. Report the assignment and any model substitution. If project roles are unavailable, give a generic worker the same brief and model settings.

Publish only the experiments directory to the unrenderer training review Vercel project when publication is requested. Use workspace Minecraft roles only for game-dependent export verification. Routine review uses saved captures.

When requesting Jeremy's input on screenshots, use the [guided visual review workflow](.agents/skills/unrenderer-visual-review/SKILL.md) and prepare a new manifest in the existing review site. Keep the same application for subsequent rounds.
