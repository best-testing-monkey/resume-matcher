import re, sys
from pathlib import Path
src = Path("resumes/cv_tim_jansen_compact.md").read_text()
out = Path(sys.argv[1])
tools = src
for t in ["Playwright/TypeScript", "Playwright, ", "Cypress, ", "TypeScript, ", ", TypeScript", "Playwright", "Cypress", "TypeScript"]:
    tools = tools.replace(t, "")
(out / "no_tools.md").write_text(tools)
dutch = src.replace("Almere, NL. Dutch (fluent), English (fluent), German (reading).",
                    "Bangalore, India. English (fluent), Hindi (fluent). Does not speak Dutch. Available 8 hours per week, on site in Bangalore only.")
assert dutch != src
(out / "no_dutch.md").write_text(dutch)
head = src.split("## Experience")[0]
head = head.replace("Senior Test Automation Engineer / QA Engineer, 15+ years.", "Junior Test Engineer, 1 year of experience.")
head = head.replace(", coaching junior testers. Experience as sole QA owning quality for a whole team.", ".")
(out / "junior.md").write_text(head + """## Experience

**CJIB, Leeuwarden - Jan 2026 to present - Junior Test Engineer (first IT job)**
Member of a team building a traffic-fine processing system, supervised by a senior tester. Writes Playwright/TypeScript frontend tests and Cucumber/Java backend tests from existing test cases, runs manual regression tests and reports bugs in JIRA. Takes part in Scrum ceremonies.
""")
