# Before submission

- Confirm the project title with the full team.
- Fill in Simrah Ahmed's and Zainab Saghir's registration numbers and have each member confirm their contribution role in the README.
- Regenerate the report tables, figure 09, and written summary from the completed adaptation CSVs:
  `python src\make_report_tables.py`
  `python src\make_figures.py`
  `python src\make_summary.py`
- Complete a clean installation check on a fresh machine/environment; record Python and package versions and whether the documented commands worked.
- The optional demo and its fresh-install test harness are not included. To add them, prepare a small validation-only bundle, implement a command-line scoring demo that loads the frozen model and prints per-window scores, then validate it from a clean environment without accessing the O3 test split.
- Review the post-hoc adaptation trade-off result and its six-source-file limitation before submission.
