package core

import (
	"math"
	"math/rand"
)

// assignLevels samples each node's maximum HNSW layer from the standard
// exponential distribution using one seeded PRNG stream.
func assignLevels(count int, maxDegree int, seed int64) []int {
	levels := make([]int, count)
	if count == 0 {
		return levels
	}

	rng := rand.New(rand.NewSource(seed))
	for id := range count {
		levels[id] = sampleLevel(rng, maxDegree)
	}
	return levels
}

func sampleLevel(rng *rand.Rand, maxDegree int) int {
	if maxDegree <= 1 {
		// The logarithmic sampler is undefined for M <= 1, so such sparse
		// configurations fall back to a single-layer graph.
		return 0
	}
	u := rng.Float64()
	if u == 0 {
		u = math.SmallestNonzeroFloat64
	}
	return int(-math.Log(u) / math.Log(float64(maxDegree)))
}

// maxAssignedLayer returns the highest sampled layer in a level table.
func maxAssignedLayer(levels []int) int {
	maxLayer := 0
	for _, level := range levels {
		if level > maxLayer {
			maxLayer = level
		}
	}
	return maxLayer
}

// levelSampler advances the level PRNG stream captured by assignLevels.
// AddVector reconstructs it after Load from cfg.Seed and count instead of
// persisting PRNG state.
type levelSampler struct {
	rng   *rand.Rand
	count int
}

func newLevelSampler(seed int64) *levelSampler {
	return &levelSampler{rng: rand.New(rand.NewSource(seed))}
}

func (s *levelSampler) advance(count int, maxDegree int) {
	for s.count < count {
		s.next(maxDegree)
	}
}

func (s *levelSampler) next(maxDegree int) int {
	s.count++
	return sampleLevel(s.rng, maxDegree)
}
