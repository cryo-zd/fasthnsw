package core

import "fmt"

// validateGraphShape checks that index metadata and layer dimensions agree.
// It is the cheap invariant pass used before incremental mutation; full edge
// validation lives in validateLayerAdjacency at persistence boundaries.
func validateGraphShape(dim int, count int, vectors []float32, levels []int, layers [][][]int, entryPoint int, maxLayer int) error {
	if count <= 0 {
		return fmt.Errorf("fasthnsw: index has no vectors")
	}
	if dim <= 0 {
		return fmt.Errorf("fasthnsw: index dimension must be positive")
	}
	if len(vectors) != count*dim {
		return fmt.Errorf("fasthnsw: flat vector length %d does not match count*dim %d", len(vectors), count*dim)
	}
	if len(levels) != count {
		return fmt.Errorf("fasthnsw: level count %d does not match vector count %d", len(levels), count)
	}
	if entryPoint < 0 || entryPoint >= count {
		return fmt.Errorf("fasthnsw: entry point %d out of range", entryPoint)
	}
	if maxLayer < 0 || len(layers) != maxLayer+1 {
		return fmt.Errorf("fasthnsw: layer count %d does not match max layer %d", len(layers), maxLayer)
	}
	for layer, adjacency := range layers {
		if len(adjacency) != count {
			return fmt.Errorf("fasthnsw: layer %d adjacency length %d does not match vector count %d", layer, len(adjacency), count)
		}
	}
	return nil
}

// validateLayerAdjacency validates every layer edge: range, self/duplicate
// neighbors, layer membership, and the HNSW degree bound.
func validateLayerAdjacency(cfg Config, levels []int, layers [][][]int, count int, entryPoint int, maxLayer int) error {
	if len(levels) != count {
		return fmt.Errorf("fasthnsw: level count %d does not match vector count %d", len(levels), count)
	}
	if entryPoint < 0 || entryPoint >= count {
		return fmt.Errorf("fasthnsw: entry point %d out of range", entryPoint)
	}
	if len(layers) != maxLayer+1 {
		return fmt.Errorf("fasthnsw: layer count %d does not match max layer %d", len(layers), maxLayer)
	}
	for layer, adjacency := range layers {
		if len(adjacency) != count {
			return fmt.Errorf("fasthnsw: layer %d adjacency length %d does not match vector count %d", layer, len(adjacency), count)
		}
		maxDegree := layerMaxDegree(cfg, layer)
		for sourceID, neighbors := range adjacency {
			if levels[sourceID] < layer {
				if len(neighbors) != 0 {
					return fmt.Errorf("fasthnsw: layer %d node %d is below layer but has neighbors", layer, sourceID)
				}
				continue
			}
			if len(neighbors) > maxDegree {
				return fmt.Errorf("fasthnsw: layer %d node %d has degree %d above bound %d", layer, sourceID, len(neighbors), maxDegree)
			}
			seen := make(map[int]bool, len(neighbors))
			for _, neighborID := range neighbors {
				if neighborID < 0 || neighborID >= count {
					return fmt.Errorf("fasthnsw: layer %d node %d neighbor %d out of range", layer, sourceID, neighborID)
				}
				if neighborID == sourceID {
					return fmt.Errorf("fasthnsw: layer %d node %d contains self-neighbor", layer, sourceID)
				}
				if levels[neighborID] < layer {
					return fmt.Errorf("fasthnsw: layer %d node %d links to node %d below layer", layer, sourceID, neighborID)
				}
				if seen[neighborID] {
					return fmt.Errorf("fasthnsw: layer %d node %d contains duplicate neighbor %d", layer, sourceID, neighborID)
				}
				seen[neighborID] = true
			}
		}
	}
	if levels[entryPoint] < maxLayer {
		return fmt.Errorf("fasthnsw: entry point %d is below max layer %d", entryPoint, maxLayer)
	}
	return nil
}

// validateGraphForMutation guards AddVector before it mutates index state.
func (idx *Index) validateGraphForMutation() error {
	if !idx.graphReady {
		return ErrIndexNotBuilt
	}
	return validateGraphShape(idx.dim, idx.count, idx.vectors, idx.levels, idx.layers, idx.entryPoint, idx.maxLayer)
}
