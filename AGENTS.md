# Working on unrenderer

Use the [project plan](PROJECT_PLAN.md) for the current milestone. Keep capture generation, Minecraft client automation, and native fixture repairs in minecraft-image-reconstruction. Treat its released frames as read-only. Only training and evaluation may access labels. Test prediction with a standalone RGB file and checkpoint.

Use private run directories and family-frozen development manifests. Record code, data, preprocessing, configuration, checkpoint and evaluator revisions for comparisons. Use scripts for per-frame work. Reserve sealed examples for an explicitly scheduled milestone. Publish implementation branches after focused checks.
