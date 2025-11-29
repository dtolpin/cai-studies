package main

import (
	"bitbucket.org/dtolpin/gocai/domain/gridworld"
	"encoding/json"
	"log"
	"os"
)

func main() {
	var (
		fname string
		gw    *gridworld.T
	)
	switch len(os.Args) {
	case 1:
		fname = "instance.json"
	case 2:
		fname = os.Args[1]
	}
	gw = gridworld.New(3, 1,
		gridworld.Landscape{
			gridworld.Goal: {{0, 0}, {2, 0}},
		},
		1.0,
		1.0)

	file, err := os.Create(fname)
	if err != nil {
		log.Fatalf("failed to open '%s': %v", fname, err)
	}
	defer file.Close()

	encoder := json.NewEncoder(file)
	if err := encoder.Encode(gw); err != nil {
		log.Fatalf("failed to encode %v as JSON: %v", gw, err)
	}
}
