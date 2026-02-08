package main

import (
	"bitbucket.org/dtolpin/gocai/domain/tireworld"
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"regexp"
    "slices"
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
	instance := tireworld.Instance{}

	instance.Roads = make(map[int][]int)
	nodeMap := make(map[string]int)

	// Compile regex patterns once
	locationRe := regexp.MustCompile(`^\s*location\s*:\s*\{(.*)\}`)
	roadRe := regexp.MustCompile(`^\s*road\((.*),(.*)\);`)
	spareRe := regexp.MustCompile(`^\s*spare-in\((.*)\);`)
    startRe := regexp.MustCompile(`^\s*vehicle-at\((.*)\);`)
	goalRe := regexp.MustCompile(`^\s*goal-location\((.*)\);`)
	flatProbRe := regexp.MustCompile(`^\s*FLAT-PROB\s*=\s*(.*);`)
	horizonRe := regexp.MustCompile(`^\s*horizon\s*=\s*(.*);`)

	scanner := bufio.NewScanner(os.Stdin)

	for scanner.Scan() {
		line := scanner.Text()

		if matches := locationRe.FindStringSubmatch(line); matches != nil {
			nodes := strings.Split(matches[1], ",")
			for i, n := range nodes {
				n = strings.TrimSpace(n)
				nodes[i] = n
				nodeMap[n] = i
			}
			instance.Nodes = nodes
			continue
		}

		if matches := roadRe.FindStringSubmatch(line); matches != nil {
			node := nodeMap[strings.TrimSpace(matches[1])]
			road := nodeMap[strings.TrimSpace(matches[2])]
			instance.Roads[node] = append(instance.Roads[node], road)
			continue
		}

		if matches := spareRe.FindStringSubmatch(line); matches != nil {
			spare := nodeMap[strings.TrimSpace(matches[1])]
            if !slices.Contains(instance.Spares, spare) {
                instance.Spares = append(instance.Spares, spare)
            }
			continue
		}

		if matches := startRe.FindStringSubmatch(line); matches != nil {
			instance.Start = nodeMap[strings.TrimSpace(matches[1])]
			continue
		}

		if matches := goalRe.FindStringSubmatch(line); matches != nil {
			instance.Goal = nodeMap[strings.TrimSpace(matches[1])]
			continue
		}

		if matches := flatProbRe.FindStringSubmatch(line); matches != nil {
			val, err := strconv.ParseFloat(strings.TrimSpace(matches[1]), 64)
			if err != nil {
				log.Fatalf("failed to parse '%s': %v", line, err)
			}
			instance.FlatProb = val
			continue
		}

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
