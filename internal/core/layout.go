package core

import "math/rand"

// constructionLayout is the Algorithm 7 relabeling layout: labels maps
// construction-local ids to original node ids, and layerCounts[i] is the
// prefix length for D_i = {u | level(u) >= i}.
type constructionLayout struct {
	labels      []int
	layerCounts []int
}

// buildConstructionLayout groups nodes by descending level so every layer is a
// contiguous prefix of the construction buffers. This mirrors the relabeling
// order of Algorithm 7 without changing the index's external node ids.
func buildConstructionLayout(levels []int, maxLayer int) constructionLayout {
	labels := make([]int, 0, len(levels))
	layerCounts := make([]int, maxLayer+1)
	for layer := maxLayer; layer >= 0; layer-- {
		for id, assignedLayer := range levels {
			if assignedLayer == layer {
				labels = append(labels, id)
			}
		}
		layerCounts[layer] = len(labels)
	}

	return constructionLayout{
		labels:      labels,
		layerCounts: layerCounts,
	}
}

// copyLayoutVectors creates the construction-local vector buffer matching
// layout.labels, so each layer can use a contiguous prefix as in Algorithm 7.
func copyLayoutVectors(labels []int, vectors []float32, dim int) []float32 {
	out := make([]float32, len(labels)*dim)
	for localID, globalID := range labels {
		copy(out[localID*dim:(localID+1)*dim], vectorAt(vectors, dim, globalID))
	}
	return out
}

// selectEntryPointFromLayout picks a deterministic seeded-random node from the
// exact top-layer segment of a construction layout.
func selectEntryPointFromLayout(layout constructionLayout, layer int, seed int64) int {
	count := layout.layerCounts[layer]
	higherCount := 0
	if layer+1 < len(layout.layerCounts) {
		higherCount = layout.layerCounts[layer+1]
	}
	top := layout.labels[higherCount:count]
	if len(top) == 0 {
		return -1
	}
	rng := rand.New(rand.NewSource(mixSeed(seed, int64(layer), int64(len(top)))))
	return top[rng.Intn(len(top))]
}

// mapLayerAdjacencyToGlobal expands one layer's local-id adjacency table to the
// index-wide shape adjacency[globalNodeID] -> global neighbor ids. Nodes that
// are not present in the layer keep a nil adjacency slice.
func mapLayerAdjacencyToGlobal(localAdjacency [][]int, labels []int, totalCount int) [][]int {
	globalAdjacency := make([][]int, totalCount)
	for localID, neighbors := range localAdjacency {
		globalID := labels[localID]
		globalNeighbors := make([]int, len(neighbors))
		for i, localNeighborID := range neighbors {
			globalNeighbors[i] = labels[localNeighborID]
		}
		globalAdjacency[globalID] = globalNeighbors
	}
	return globalAdjacency
}
