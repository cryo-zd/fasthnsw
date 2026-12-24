package core

import "fmt"

// buildPrunedLayer converts per-node candidate lists into one adjacency layer
// using local node ids.
//
// Each node's forward candidates are pruned, retained edges are added in the
// reverse direction, and the merged lists are pruned again so reverse-edge
// repair cannot violate the degree bound. Only node-local pruning is
// parallelized; reverse-edge merging stays serial so append order does not
// depend on worker scheduling.
func buildPrunedLayer(candidates [][]candidate, maxDegree int, mode pruneMode, vectors []float32, dim int, metric Metric, workers int) ([][]int, error) {
	count := len(vectors) / dim
	adjacency := make([][]int, count)
	if count == 0 {
		return adjacency, nil
	}

	forward := make([][]candidate, count)
	err := parallelForNodesErr(count, workers, func(_ int, sourceID int) error {
		pruned, err := applyPruneMode(sourceID, candidates[sourceID], maxDegree, mode, vectors, dim, metric)
		if err != nil {
			return err
		}
		forward[sourceID] = pruned
		return nil
	})
	if err != nil {
		return nil, err
	}

	merged := make([][]candidate, count)
	for sourceID, pruned := range forward {
		merged[sourceID] = append(merged[sourceID], pruned...)
		for _, neighbor := range pruned {
			merged[neighbor.id] = append(merged[neighbor.id], candidate{id: sourceID})
		}
	}

	err = parallelForNodesErr(count, workers, func(_ int, sourceID int) error {
		pruned, err := applyPruneMode(sourceID, merged[sourceID], maxDegree, mode, vectors, dim, metric)
		if err != nil {
			return err
		}
		adjacency[sourceID] = candidateIDs(pruned)
		return nil
	})
	if err != nil {
		return nil, err
	}
	return adjacency, nil
}

func applyPruneMode(sourceID int, candidates []candidate, maxDegree int, mode pruneMode, vectors []float32, dim int, metric Metric) ([]candidate, error) {
	switch mode.kind {
	case pruneKindRNG:
		return rngPrune(sourceID, candidates, maxDegree, vectors, dim, metric)
	case pruneKindAlpha:
		return alphaPrune(sourceID, candidates, maxDegree, mode.alphaDegrees, vectors, dim, metric)
	default:
		return nil, fmt.Errorf("fasthnsw: unsupported prune mode %d", mode.kind)
	}
}
