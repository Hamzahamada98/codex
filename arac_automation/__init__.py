"""Automation toolkit for recurring ARAC operations.

Three independent, config-driven modules:
  - points  : bulk creation of measurement/control points
  - limits  : bulk adjustment of thresholds/tolerances
  - alerts  : detection, classification and notification of out-of-limit values

See config.example.yaml for the configuration schema and README_ARAC_AUTOMATION.md
for the open questions that still need to be answered to fully tailor this to a
specific ARAC installation (exact data schema, API/DB access, notification targets).
"""

__version__ = "0.1.0"
