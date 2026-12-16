"""The deployment-wide server settings an administrator changes in the app (plan 25 card E2).

``model`` holds the validated document, ``store`` reads it (cached under a counter), ``service`` saves it and builds the
wire answer. Entry points read the settings once and pass the section they need down as a value; no helper opens a
session of its own and no module keeps a process-global copy (plan 25 section 4.5).
"""
