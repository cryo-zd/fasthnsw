package core

import "slices"

const minApproxKNNGIterations = 4

// layerMaxDegree returns the HNSW degree bound for a layer: 2*M at the base
// layer and M above it.
func layerMaxDegree(cfg Config, layer int) int {
	if layer == 0 {
		return 2 * cfg.M
	}
	return cfg.M
}

// buildHNSWLayer builds one layer over labels and matching compact vectors.
// Layer-local ids are used throughout the construction pipeline; the caller
// maps the returned adjacency table back to global node ids. Tiny layers are
// made complete because their degree already fits the layer bound.
func buildHNSWLayer(layer int, labels []int, vectors []float32, dim int, cfg Config, maxDegree int) ([][]int, error) {
	if len(labels)-1 <= maxDegree {
		return buildCompleteLayer(labels, vectors, dim, cfg.Metric), nil
	}
	return buildIterNSGLayer(layer, labels, vectors, dim, cfg, maxDegree)
}

// buildCompleteLayer connects every node in a tiny layer to every other layer
// node. Neighbor order follows distance then global node id so the result is
// deterministic and independent of construction-local relabeling.
func buildCompleteLayer(labels []int, vectors []float32, dim int, metric Metric) [][]int {
	adjacency := make([][]int, len(labels))
	for sourceLocalID := range labels {
		source := vectorAt(vectors, dim, sourceLocalID)
		neighbors := make([]candidate, 0, len(labels)-1)
		for neighborLocalID := range labels {
			if neighborLocalID == sourceLocalID {
				continue
			}
			neighbors = append(neighbors, candidate{
				id:       neighborLocalID,
				distance: distance(metric, source, vectorAt(vectors, dim, neighborLocalID)),
			})
		}
		slices.SortFunc(neighbors, func(a, b candidate) int {
			return compareDistanceID(a.distance, labels[a.id], b.distance, labels[b.id])
		})
		adjacency[sourceLocalID] = candidateIDs(neighbors)
	}
	return adjacency
}

// buildIterNSGLayer builds one non-trivial layer using the IterNSG pipeline:
// approximate KNNG initialization, k-CNA candidate acquisition, candidate
// refinement against an alpha-pruned intermediate graph until the quality
// target is met, then final RNG pruning for the HNSW layer.
func buildIterNSGLayer(layer int, labels []int, vectors []float32, dim int, cfg Config, maxDegree int) ([][]int, error) {
	initialK := min(cfg.K0, len(labels)-1)
	candidateK := min(cfg.CandidateK, len(labels)-1)

	initialKNNG, err := approximateKNNGCandidates(
		vectors,
		dim,
		cfg.Metric,
		initialK,
		mixSeed(cfg.Seed, int64(layer), int64(len(labels))),
		approxKNNGIterations(cfg),
		cfg.Workers,
	)
	if err != nil {
		return nil, err
	}

	searchEf := min(cfg.ConstructionL, len(labels)-1)
	initialGraph := candidatesToAdjacency(initialKNNG)
	candidates := acquireCandidatesByGraphSearch(initialGraph, vectors, dim, cfg.Metric, candidateK, searchEf, cfg.Workers)

	refreshCfg := fastHNSWOptKCNAConfig(cfg, candidateK, searchEf, maxDegree)
	controlSeed := mixSeed(cfg.Seed, int64(layer), int64(candidateK))
	qualityCfg := candidateQualityConfig{
		TargetRecall: cfg.CandidateRecall,
		Controls:     cfg.CandidateControls,
		ControlIDs:   selectCandidateControls(len(labels), cfg.CandidateControls, controlSeed),
		Seed:         controlSeed,
		K:            candidateK,
		Workers:      cfg.Workers,
	}
	candidates, _, err = refineCandidatesUntilRecall(candidates, refreshCfg, qualityCfg, vectors, dim, cfg.Metric, cfg.Iterations)
	if err != nil {
		return nil, err
	}

	return buildFinalHNSWLayer(candidates, maxDegree, vectors, dim, cfg.Metric, cfg.Workers)
}

func buildFinalHNSWLayer(candidates [][]candidate, maxDegree int, vectors []float32, dim int, metric Metric, workers int) ([][]int, error) {
	return buildPrunedLayer(candidates, maxDegree, rngPruneMode(), vectors, dim, metric, workers)
}

// fastHNSWOptKCNAConfig maps the public construction config to one candidate
// refresh round. HNSW layers are RNG indexes: intermediate graphs are pruned
// without NSG-style DFS connectivity repair (paper Section 5.3).
func fastHNSWOptKCNAConfig(cfg Config, candidateK int, searchEf int, maxDegree int) optKCNAConfig {
	return optKCNAConfig{
		CandidateK:   candidateK,
		SearchEf:     searchEf,
		MaxDegree:    maxDegree,
		AlphaDegrees: cfg.Alpha,
		Workers:      cfg.Workers,
	}
}

// approxKNNGIterations derives the initializer effort from Iterations while
// keeping it independent of the IterNSG refinement loop count.
func approxKNNGIterations(cfg Config) int {
	rounds := cfg.Iterations * 2
	if rounds < minApproxKNNGIterations {
		return minApproxKNNGIterations
	}
	return rounds
}
