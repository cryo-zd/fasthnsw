package core

import "fmt"

// candidate is one construction-time neighbor candidate for a source node.
// It stays separate from Result because construction code attaches pruning and
// graph-building data while Search results remain a stable user-facing type.
type candidate struct {
	id       int
	distance float32
}

// betterCandidate reports whether a should sort before b in candidate order:
// distance ascending, then smaller id.
func betterCandidate(a, b candidate) bool {
	return compareDistanceID(a.distance, a.id, b.distance, b.id) < 0
}

// worseCandidate reports whether a should sort after b in candidate order.
func worseCandidate(a, b candidate) bool {
	return compareDistanceID(a.distance, a.id, b.distance, b.id) > 0
}

func candidateIDs(candidates []candidate) []int {
	ids := make([]int, len(candidates))
	for i, candidate := range candidates {
		ids[i] = candidate.id
	}
	return ids
}

// exactCandidates computes exact per-node k-nearest candidate lists.
//
// This O(n^2) builder is the correctness baseline for pruning, IterNSG, recall
// checks, and tiny-layer fallbacks. It excludes each source node itself and
// returns candidates sorted by distance then id.
func exactCandidates(vectors []float32, dim int, metric Metric, k int, workers int) ([][]candidate, error) {
	if dim <= 0 {
		return nil, fmt.Errorf("fasthnsw: vector dimension must be positive")
	}
	if len(vectors)%dim != 0 {
		return nil, fmt.Errorf("fasthnsw: flat vector storage is not aligned to dimension")
	}
	if k <= 0 {
		return nil, fmt.Errorf("fasthnsw: k must be positive")
	}

	count := len(vectors) / dim
	out := make([][]candidate, count)
	if count <= 1 {
		return out, nil
	}

	limit := min(k, count-1)
	parallelForNodes(count, workers, func(_ int, sourceID int) {
		out[sourceID] = exactCandidatesForNode(vectors, dim, metric, sourceID, limit)
	})
	return out, nil
}

// exactCandidatesForNode scans all other vectors and keeps the nearest limit
// candidates for one source node.
func exactCandidatesForNode(vectors []float32, dim int, metric Metric, sourceID int, limit int) []candidate {
	source := vectorAt(vectors, dim, sourceID)
	best := make(candidateMaxHeap, 0, limit)

	count := len(vectors) / dim
	for id := range count {
		if id == sourceID {
			continue
		}
		next := candidate{
			id:       id,
			distance: distance(metric, source, vectorAt(vectors, dim, id)),
		}
		if best.Len() < limit {
			best.push(next)
			continue
		}
		if betterCandidate(next, best.worst()) {
			best.replaceWorst(next)
		}
	}

	return best.sorted()
}
