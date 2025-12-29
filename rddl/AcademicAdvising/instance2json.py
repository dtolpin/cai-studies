import sys
import re

instance = {}
prerequisites = {}
requirements = []
courses = []
coursemap = {}
for line in sys.stdin:
	m = re.match(r"^\s*course\s*:\s*{(.*)}", line)
	if m:
		courses = [c.strip() for c in m.group(1).split(",")]
		for i, c in enumerate(courses):
			coursemap[c] = i
		instance['courses'] = courses
		continue
	m = re.match(r"^\s*PREREQ\((.*),(.*)\);", line)
	if m:
		c, pre = coursemap[m.group(1).strip()], coursemap[m.group(2).strip()]
		pres = []
		if c in prerequisites:
			pres = prerequisites[c]
		prerequisites[c] = pres + [pre]
		continue
	m = re.match(r"^\s*PROGRAM_REQUIREMENT\((.*)\);", line)
	if m:
		requirements.append(coursemap[m.group(1).strip()])
	m = re.match(r"^\s*max-nondef-actions\s*=\s*(.*);", line)
	if m:
		instance['max-nondef-actions'] = int(m.group(1))
		continue
	m = re.match(r"^\s*horizon\s*=\s*(.*);", line)
	if m:
		instance['horizion'] = int(m.group(1))
		continue
instance['prerequisites'] = prerequisites
instance['requirements'] = requirements
print(instance)



