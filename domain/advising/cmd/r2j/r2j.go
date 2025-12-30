package main

import (
	"bitbucket.org/dtolpin/gocai/domain/advising"
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"regexp"
	"strconv"
	"strings"
)

var (
	INDENT = false
)

func init() {
	flag.Usage = func() {
		fmt.Printf("r2j [OPTIONS] < instance.rddl > instance.json")
		flag.PrintDefaults()
	}
	flag.BoolVar(&INDENT, "indent", INDENT, "indent json")
	flag.Parse()
}

func main() {
	instance := advising.Instance{}

	instance.Prerequisites = make(map[int][]int)
	courseMap := make(map[string]int)

	// Compile regex patterns once
	courseRe := regexp.MustCompile(`^\s*course\s*:\s*\{(.*)\}`)
	prereqRe := regexp.MustCompile(`^\s*PREREQ\((.*),(.*)\);`)
	requirementRe := regexp.MustCompile(`^\s*PROGRAM_REQUIREMENT\((.*)\);`)
	maxActionsRe := regexp.MustCompile(`^\s*max-nondef-actions\s*=\s*(.*);`)
	horizonRe := regexp.MustCompile(`^\s*horizon\s*=\s*(.*);`)

	scanner := bufio.NewScanner(os.Stdin)

	for scanner.Scan() {
		line := scanner.Text()

		// Check for course definition
		if matches := courseRe.FindStringSubmatch(line); matches != nil {
			courses := strings.Split(matches[1], ",")
			for i, c := range courses {
				c = strings.TrimSpace(c)
				courses[i] = c
				courseMap[c] = i
			}
			instance.Courses = courses
			continue
		}

		// Check for prerequisite
		if matches := prereqRe.FindStringSubmatch(line); matches != nil {
			course := courseMap[strings.TrimSpace(matches[1])]
			prereq := courseMap[strings.TrimSpace(matches[2])]
			instance.Prerequisites[course] = append(instance.Prerequisites[course], prereq)
			continue
		}

		// Check for program requirement
		if matches := requirementRe.FindStringSubmatch(line); matches != nil {
			req := courseMap[strings.TrimSpace(matches[1])]
			instance.Requirements = append(instance.Requirements, req)
			continue
		}

		// Check for max-nondef-actions
		if matches := maxActionsRe.FindStringSubmatch(line); matches != nil {
			val, err := strconv.Atoi(strings.TrimSpace(matches[1]))
			if err != nil {
				log.Fatalf("failed to parse '%s': %v", line, err)
			}
			instance.MaxNondefActions = val
			continue
		}

		// Check for horizon
		if matches := horizonRe.FindStringSubmatch(line); matches != nil {
			val, err := strconv.Atoi(strings.TrimSpace(matches[1]))
			if err != nil {
				log.Fatalf("failed to parse '%s': %v", line, err)
			}
			instance.Horizon = val
			continue
		}
	}

	if err := scanner.Err(); err != nil {
		log.Fatalf("Error reading input: %v\n", err)
	}

	b, err := func() ([]byte, error) {
		if INDENT {
			return json.MarshalIndent(instance, "", "\t")
		} else {
			return json.Marshal(instance)
		}
	}()
	if err != nil {
		log.Fatalf("failed to encode %v as JSON: %v", instance, err)
	}
	fmt.Println(string(b))
}
