package core

import (
	"fmt"
	"math/rand"
	"slices"
)

// optKCNAConfig controls one OptKCNA candidate-refresh step.
type optKCNAConfig struct {
	CandidateK   int
	SearchEf     int
	MaxDegree    int
	AlphaDegrees float64
	Workers      int
}

type candidateQualityConfig struct {
	TargetRecall float64
	Controls     int
	ControlIDs   []int
	Seed         int64
	K            int
	Workers      int
}

type candidateRefinementStats struct {
	InitialRecall float64
	FinalRecall   float64
	Iterations    int
}

// optKCNA refreshes k-CNA candidates by searching an intermediate alpha-PG.
// The current candidate lists are pruned into a temporary alpha graph without
// NSG-style DFS connectivity repair (paper Section 5.3), then every node
// searches that graph with its own vector as the query and keeps up to
// CandidateK non-self neighbors.
func optKCNA(candidates [][]candidate, cfg optKCNAConfig, vectors []float32, dim int, metric Metric) ([][]candidate, error) {
	count, err := validateOptKCNAInput(candidates, cfg, vectors, dim, metric)
	if err != nil {
		return nil, err
	}
	if count == 0 {
		return [][]candidate{}, nil
	}

	alphaGraph, err := buildPrunedLayer(candidates, cfg.MaxDegree, alphaPruneMode(cfg.AlphaDegrees), vectors, dim, metric, cfg.Workers)
	if err != nil {
		return nil, err
	}

	refreshed := make([][]candidate, count)
	workerCount := effectiveWorkerCount(cfg.Workers, count)
	scratches := makeGraphSearchScratches(workerCount, count, cfg.SearchEf)
	parallelForNodes(count, cfg.Workers, func(workerID int, sourceID int) {
		results := graphSearchLayer(alphaGraph, vectors, dim, metric, sourceID, vectorAt(vectors, dim, sourceID), cfg.SearchEf, &scratches[workerID])
		refreshed[sourceID] = candidatesFromResults(sourceID, results, cfg.CandidateK)
	})
	return refreshed, nil
}

func validateOptKCNAInput(candidates [][]candidate, cfg optKCNAConfig, vectors []float32, dim int, metric Metric) (int, error) {
	if cfg.CandidateK <= 0 {
		return 0, fmt.Errorf("fasthnsw: CandidateK must be positive")
	}
	if cfg.SearchEf < cfg.CandidateK {
		return 0, fmt.Errorf("fasthnsw: SearchEf must be greater than or equal to CandidateK")
	}
	if cfg.MaxDegree <= 0 {
		return 0, fmt.Errorf("fasthnsw: MaxDegree must be positive")
	}
	if cfg.AlphaDegrees < minAlpha || cfg.AlphaDegrees > maxAlphaDegrees {
		return 0, fmt.Errorf("fasthnsw: AlphaDegrees must be in [%.0f, %.0f]", float64(minAlpha), float64(maxAlphaDegrees))
	}
	if cfg.Workers < 0 {
		return 0, fmt.Errorf("fasthnsw: Workers must be positive")
	}
	if !validMetric(metric) {
		return 0, fmt.Errorf("fasthnsw: unsupported metric %d", metric)
	}
	if dim <= 0 {
		return 0, fmt.Errorf("fasthnsw: vector dimension must be positive")
	}
	if len(vectors)%dim != 0 {
		return 0, fmt.Errorf("fasthnsw: flat vector storage is not aligned to dimension")
	}

	count := len(vectors) / dim
	if len(candidates) != count {
		return 0, fmt.Errorf("fasthnsw: candidate list count %d, want %d", len(candidates), count)
	}
	return count, nil
}

func candidatesFromResults(sourceID int, results []Result, limit int) []candidate {
	out := make([]candidate, 0, limit)
	for _, result := range results {
		if result.ID == sourceID {
			continue
		}
		out = append(out, candidate{id: result.ID, distance: result.Distance})
		if len(out) >= limit {
			break
		}
	}
	return out
}

// acquireCandidatesByGraphSearch implements the Algorithm 6 transition from an
// initial KNNG to k-CNA candidate sets: each node searches the current graph
// using its own vector as the query and keeps the nearest k non-self results.
func acquireCandidatesByGraphSearch(adjacency [][]int, vectors []float32, dim int, metric Metric, candidateK int, searchEf int, workers int) [][]candidate {
	out := make([][]candidate, len(adjacency))
	workerCount := effectiveWorkerCount(workers, len(adjacency))
	scratches := makeGraphSearchScratches(workerCount, len(adjacency), searchEf)
	parallelForNodes(len(adjacency), workers, func(workerID int, sourceID int) {
		results := graphSearchLayer(adjacency, vectors, dim, metric, sourceID, vectorAt(vectors, dim, sourceID), searchEf, &scratches[workerID])
		out[sourceID] = candidatesFromResults(sourceID, results, candidateK)
	})
	return out
}

func candidatesToAdjacency(candidates [][]candidate) [][]int {
	adjacency := make([][]int, len(candidates))
	for sourceID, sourceCandidates := range candidates {
		adjacency[sourceID] = candidateIDs(sourceCandidates)
	}
	return adjacency
}

// refineCandidatesUntilRecall follows Algorithm 6's stopping rule: estimate
// candidate quality before refining and after each OptKCNA round, stopping when
// the target recall is met or maxIterations is reached.
func refineCandidatesUntilRecall(candidates [][]candidate, refreshCfg optKCNAConfig, qualityCfg candidateQualityConfig, vectors []float32, dim int, metric Metric, maxIterations int) ([][]candidate, candidateRefinementStats, error) {
	recall, err := estimateCandidateRecall(candidates, qualityCfg, vectors, dim, metric)
	if err != nil {
		return nil, candidateRefinementStats{}, err
	}
	stats := candidateRefinementStats{InitialRecall: recall, FinalRecall: recall}
	for stats.Iterations < maxIterations && stats.FinalRecall < qualityCfg.TargetRecall {
		candidates, err = optKCNA(candidates, refreshCfg, vectors, dim, metric)
		if err != nil {
			return nil, candidateRefinementStats{}, err
		}
		stats.Iterations++
		stats.FinalRecall, err = estimateCandidateRecall(candidates, qualityCfg, vectors, dim, metric)
		if err != nil {
			return nil, candidateRefinementStats{}, err
		}
	}
	return candidates, stats, nil
}

// estimateCandidateRecall is the paper's r-hat estimator for k-CNA quality. It
// compares candidate lists on a deterministic control subset against exact
// neighbors for those controls.
func estimateCandidateRecall(candidates [][]candidate, cfg candidateQualityConfig, vectors []float32, dim int, metric Metric) (float64, error) {
	if cfg.K <= 0 {
		return 0, nil
	}
	count := len(vectors) / dim
	if count == 0 {
		return 1, nil
	}
	controls := cfg.ControlIDs
	if controls == nil {
		controls = selectCandidateControls(count, cfg.Controls, cfg.Seed)
	}
	controlHits := make([]int, len(controls))
	controlTotals := make([]int, len(controls))
	parallelForNodes(len(controls), cfg.Workers, func(_ int, controlIndex int) {
		sourceID := controls[controlIndex]
		exact := exactCandidatesForNode(vectors, dim, metric, sourceID, min(cfg.K, count-1))
		sourceHits, sourceTotal := countHitsAtK(candidateIDs(candidates[sourceID]), candidateIDs(exact), cfg.K)
		controlHits[controlIndex] = sourceHits
		controlTotals[controlIndex] = sourceTotal
	})

	var hits int
	var total int
	for i := range controls {
		hits += controlHits[i]
		total += controlTotals[i]
	}
	if total == 0 {
		return 1, nil
	}
	return float64(hits) / float64(total), nil
}

// countHitsAtK counts how many got top-k ids appear in truth top-k ids. The
// returned total is the number of truth ids considered, which can be smaller
// than k for tiny candidate sets.
func countHitsAtK(got []int, truth []int, k int) (hits int, total int) {
	if k <= 0 {
		return 0, 0
	}
	truthIDs := make(map[int]bool, k)
	for i := 0; i < k && i < len(truth); i++ {
		truthIDs[truth[i]] = true
		total++
	}
	limit := min(k, len(got))
	for i := range limit {
		if truthIDs[got[i]] {
			hits++
		}
	}
	return hits, total
}

func selectCandidateControls(count int, maxControls int, seed int64) []int {
	if count <= 0 || maxControls == 0 {
		return nil
	}
	if maxControls >= count {
		controls := make([]int, count)
		for i := range controls {
			controls[i] = i
		}
		return controls
	}
	rng := rand.New(rand.NewSource(seed))
	perm := rng.Perm(count)
	controls := append([]int(nil), perm[:maxControls]...)
	slices.Sort(controls)
	return controls
}
