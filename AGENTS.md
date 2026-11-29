# Working on unrenderer

Use the [project plan](PROJECT_PLAN.md) for the current milestone. Keep capture generation, Minecraft client automation, and native fixture repairs in unrenderer-dataset-creation. Treat its released frames as read-only. Only training and evaluation may access labels. Test prediction with a standalone RGB file and checkpoint.

Use private run directories and family-frozen development manifests. Record code, data, preprocessing, configuration, checkpoint and evaluator revisions for comparisons. Use scripts for per-frame work. Reserve sealed examples for an explicitly scheduled milestone. Publish implementation branches after focused checks.

Use training_report_reviewer for saved pilot reviews. Generate registered build panels and checkpoint tables with evaluation.training_report and evaluation.site. Publish only the experiments directory to the unrenderer training review Vercel project. Use workspace Minecraft roles only for game-dependent export verification. Routine review uses saved captures.
