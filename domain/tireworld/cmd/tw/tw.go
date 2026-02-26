package main

import (
	"bitbucket.org/dtolpin/gocai/domain/tireworld"
	"bitbucket.org/dtolpin/gocai/vsmc"
	"bitbucket.org/dtolpin/gocai/vsmc/trace"
	"bitbucket.org/dtolpin/gomlp/mlp"
	"bitbucket.org/dtolpin/infergo/infer"
	"encoding/json"
	"flag"
	"fmt"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"log"
	"math"
	"os"
	"path/filepath"
	"strings"
)

var (
	NITER    = 50000
	NPLATEAU = 0
	NWARMUP  = 100
	RATE     = 1e-5
	MINRATE  = 0.0 // default, depends on DECAY and NITER
	DECAY    = 0.0 // default, depends on NITER
	COSINELR = false

	NSTEPS     = 40
	NPARTICLES = 10
	MPARTICLES = 1000
	MBINS      = 20

	TEMP      = 1.0
	ANNEALING = 1.0
	MINESS    = 0.2
	NODETPOL  = false
	NOSHADYN  = false

	NLAYERS = 2
	LRWIDTH = 64

	IMGPATH = "."
)

func init() {
	flag.Usage = func() {
		fmt.Printf("tw [OPTIONS] [INSTANCE.json]\n")
		flag.PrintDefaults()
	}

	flag.IntVar(&NITER, "niter", NITER,
		"number of optimization iterations")
	flag.IntVar(&NPLATEAU, "nplateau", NPLATEAU,
		"plateau size (default niter)")
	flag.IntVar(&NWARMUP, "nwarmup", NWARMUP,
		"plateau warmup")
	flag.Float64Var(&RATE, "rate", RATE,
		"learning rate")
	flag.Float64Var(&MINRATE, "minrate", MINRATE,
		"minimum learning rate")
	flag.Float64Var(&DECAY, "decay", DECAY,
		"learning rate decay (default 1 - 3/niter)")
	flag.BoolVar(&COSINELR, "cosinelr", COSINELR,
		"cosine annealing")
	flag.IntVar(&NPARTICLES, "nparticles", NPARTICLES,
		"number of SMC particles")
	flag.IntVar(&MPARTICLES, "mparticles", MPARTICLES,
		"number of evaluation particles")
	flag.IntVar(&MBINS, "mbins", MBINS,
		"number of bins in the return histogram")
	flag.Float64Var(&TEMP, "temp", TEMP,
		"annealing temperature, between 0 and 1")
	flag.Float64Var(&ANNEALING, "annealing", ANNEALING,
		"annealing decay")
	flag.Float64Var(&MINESS, "miness", MINESS,
		"ESS to trigger SMC resampling")
	flag.BoolVar(&NODETPOL, "no-deterministic-policy", NODETPOL,
		"deterministic policies not enforced")
	flag.BoolVar(&NOSHADYN, "no-shared-dynamics", NOSHADYN,
		"stochastic dynamics not shared")
	flag.IntVar(&NSTEPS, "nsteps", NSTEPS,
		"number of MDP steps")
	flag.IntVar(&NLAYERS, "nlayers", NLAYERS,
		"number of hidden layers in policy MLP")
	flag.IntVar(&LRWIDTH, "lrwidth", LRWIDTH,
		"hidden layer width of policy MLP")
	flag.StringVar(&IMGPATH, "imgpath", IMGPATH,
		"path to instance renditions")

	flag.Parse()
	if MINRATE == 0.0 {
		if DECAY == 0.0 {
			MINRATE = 0.1 * RATE
		} else {
			MINRATE = RATE * math.Pow(DECAY, float64(NITER))
		}
	}
	if DECAY == 0.0 {
		DECAY = math.Pow(MINRATE/RATE, 1/float64(NITER))
	}
	if NPLATEAU == 0 {
		NPLATEAU = NITER
	}
	if ANNEALING == 0 {
		ANNEALING = 1.0 - 3.0/float64(NITER)
	}

	flag.VisitAll(func(f *flag.Flag) {
		fmt.Printf("-%s=%v (%v)\n", f.Name, f.Value, f.DefValue)
	})
}

// evaluate evaluates the guide
func evaluate(tw *tireworld.T, guide vsmc.Guide, mparticles, horizon int, fname string) float64 {
	er := 0.0
	rs := []float64{}
	for range mparticles {
		state := tw.S0()
		r := 0.0
		for range horizon {
			proposal := guide.Proposal(state)
			action := vsmc.Sample(proposal)
			state_ := tw.Step(state, action)
			r += tw.Reward(state, action, state_)
			state = state_
		}
		er += r
		rs = append(rs, r)

	}
	er /= float64(mparticles)

	// Render return histogram
	p := plot.New()
	p.X.Label.Text = "return"
	p.Y.Label.Text = "density"

	hist, err := plotter.NewHist(plotter.Values(rs), MBINS)
	if err != nil {
		log.Fatal(err)
	}
	hist.Normalize(1.0)
	p.Add(hist)

	if err := p.Save(
		6*vg.Inch, 4*vg.Inch, fname+"-returns.png"); err != nil {
		log.Fatal(err)
	}

	// Also save returns in JSON
	rsFile, err := os.Create(fname + "-returns.json")
	if err != nil {
		log.Fatal(err)
	}
	defer rsFile.Close()

	rsEncoder := json.NewEncoder(rsFile)
	if err := rsEncoder.Encode(rs); err != nil {
		log.Fatal(err)
	}

	return er
}

// Guide is a guide that returns masked probabilities
// so that only actions to neighbors are chosen
type Guide struct {
	*vsmc.MLPGuide
	tw *tireworld.T
}

func (g *Guide) Prior(state []float64) (prior []float64) {
	neighbors := g.tw.Neighbors(g.tw.CurNode(state))
	prior = make([]float64, g.tw.NActions())
	if len(neighbors) != 0 {
		for _, neighbor := range neighbors {
			prior[neighbor] = 1 / float64(len(neighbors))
		}
	} else {
		for i := range prior {
			prior[i] = 1 / float64(len(prior))
		}
	}
	return prior
}

func (g *Guide) Proposal(state []float64) (proposal []float64) {
	neighbors := g.tw.Neighbors(g.tw.CurNode(state))
	proposal_ := g.MLPGuide.Proposal(state)
	proposal = make([]float64, g.tw.NActions())
	Z := 0.0
	for _, neighbor := range neighbors {
		proposal[neighbor] = proposal_[neighbor]
		Z += proposal[neighbor]
	}
	fmt.Printf("node=%v neighbors=%v proposal_=%v proposal=%v Z=%v\n",
		g.tw.CurNode(state),
		neighbors,
		proposal_,
		proposal,
		Z)
	if Z == 0 {
		return g.Prior(state)
	}

	for _, neighbor := range neighbors {
		proposal[neighbor] /= Z
	}
	fmt.Println(proposal)
	return proposal
}

func main() {
	if flag.NArg() != 1 {
		log.Fatalf("Expected 1 positional argument, got %d: %v",
			flag.NArg(), flag.Args())
	}
	fname := flag.Arg(0)
	name := strings.TrimSuffix(filepath.Base(fname), filepath.Ext(fname))
	ins := &tireworld.Instance{}
	file, err := os.Open(fname)
	if err != nil {
		log.Fatalf("failed to open '%s': %v", fname, err)
	}
	defer file.Close()

	decoder := json.NewDecoder(file)
	if err := decoder.Decode(ins); err != nil {
		log.Fatalf("failed to decode JSON: %v", err)
	}

	tw := tireworld.New(ins)

	log.Printf("instance %s: %+v", name, *tw)

	// Guide
	var wids []int
	wids = append(wids, tw.StateSize())
	for range NLAYERS {
		wids = append(wids, LRWIDTH)
	}
	wids = append(wids, tw.NActions())
	log.Printf("wids = %d", wids)
	guide := &Guide{vsmc.NewMLPGuide(mlp.New(wids)), tw}

	er := evaluate(tw, guide, MPARTICLES, ins.Horizon,
		filepath.Join(IMGPATH, name+"-initial"))
	log.Printf("initial expected return: %.3f", er)

	// Inference

	// SMC
	smc := vsmc.NewSMC(tw, guide, NSTEPS)
	smc.MinESS = MINESS
	smc.NoDeterministicPolicy = NODETPOL
	smc.NoSharedDynamics = NOSHADYN
	particles := make([][]float64, NPARTICLES)
	trace := trace.New(NSTEPS, NPARTICLES, tw.StateSize())

	// Variational model
	//
	// The evidence model e wraps the trace and the guide, smc
	// writes to the trace, and e reads from it.
	e := vsmc.NewMaskedMLPEvd(trace, guide.MLPGuide, tw.Mask)

	opt := infer.Adam{Rate: RATE}

	// Progress report
	var (
		gamma  = 1 - 1/max(2, float64(min(100, NITER/10)))
		Elogpy float64
	)

	// Annealing
	temp := TEMP

	// Plateau cursor
	θBest := make([]float64, len(guide.Θ))
	copy(θBest, guide.Θ)
	ElogpyBest := 0.0
	plateau := 0
	for iter := range NITER {
		s0 := tw.S0()
		for ip := range particles {
			particles[ip] = s0
		}
		logpy := smc.Sweep(particles, temp, trace)
		opt.Step(e, guide.Θ)

		if iter == 0 {
			Elogpy = logpy
			ElogpyBest = logpy
		} else {
			Elogpy = gamma*Elogpy + (1-gamma)*logpy
		}
		if (iter+1)%min(100, max(NITER/10, 1)) == 0 {
			er := evaluate(tw, guide, MPARTICLES, ins.Horizon,
				filepath.Join(IMGPATH, name))
			log.Printf(
				"iter %d: plateau %d: E(logpy): %.3f Er: %.3f",
				iter, plateau, Elogpy, er)
		}

		if Elogpy > ElogpyBest || iter < NWARMUP {
			ElogpyBest = Elogpy
			copy(θBest, guide.Θ)
			plateau = 0
		} else {
			plateau++
			if plateau == NPLATEAU {
				break
			}
		}

		if COSINELR {
			opt.Rate = MINRATE +
				0.5*(RATE-MINRATE)*(1.0+
					math.Cos(float64(iter+1)/float64(NITER)*math.Pi))
		} else {
			opt.Rate *= DECAY
		}
		temp *= ANNEALING
	}
	// Recall the best parameter vector encountered
	copy(guide.Θ, θBest)

	er = evaluate(tw, guide, 10*MPARTICLES, ins.Horizon,
		filepath.Join(IMGPATH, name+"-final"))
	log.Printf("final expected return: %.3f", er)
}
