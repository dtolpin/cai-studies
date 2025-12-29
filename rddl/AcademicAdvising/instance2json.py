import sys
import re

for line in sys.stdin:
	m = re.match(r"^\s*course\s*:\s*{(.*)}", line)
	if m:
		print("COURSES:", [c.strip() for c in m.group(1).split(",")])
		continue
	m = re.match(r"^\s*PREREQ\((.*)\);", line)
	if m:
		print("PREREQ:", [c.strip() for c in m.group(1).split(",")])
		continue
	m = re.match(r"^\s*PROGRAM_REQUIREMENT\((.*)\);", line)
	if m:
		print("PROGRAM_REQUIREMENT:", m.group(1).strip())
		continue
	m = re.match(r"^\s*max-nondef-actions\s*=\s*(.*);", line)
	if m:
		print("max-nondef-actions:", m.group(1))
		continue
	m = re.match(r"^\s*horizon\s*=\s*(.*);", line)
	if m:
		print("horizon:", m.group(1))
		continue



