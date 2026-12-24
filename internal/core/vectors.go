package core

import "fmt"

// FlattenVectors validates and copies public [][]float32 input into the flat
// vector storage used internally by Index. For cosine indexes it normalizes
// stored vectors without mutating caller input.
func FlattenVectors(vectors [][]float32, configuredDim int, metric Metric) ([]float32, int, error) {
	dim, err := validateVectors(vectors, configuredDim)
	if err != nil {
		return nil, 0, err
	}

	flat := make([]float32, len(vectors)*dim)
	for i, vector := range vectors {
		dst := flat[i*dim : (i+1)*dim]
		switch metric {
		case MetricL2:
			copy(dst, vector)
		case MetricCosine:
			if err := normalizeInto(dst, vector); err != nil {
				return nil, 0, fmt.Errorf("fasthnsw: vector %d: %w", i, err)
			}
		default:
			return nil, 0, fmt.Errorf("fasthnsw: unsupported metric %d", metric)
		}
	}
	return flat, dim, nil
}

// validateVectors checks the public dataset shape and returns its dimension.
func validateVectors(vectors [][]float32, configuredDim int) (int, error) {
	if len(vectors) == 0 {
		return 0, fmt.Errorf("fasthnsw: vectors must not be empty")
	}

	dim := configuredDim
	if dim == 0 {
		dim = len(vectors[0])
	}
	if dim <= 0 {
		return 0, fmt.Errorf("fasthnsw: vector dimension must be positive")
	}

	for i, vector := range vectors {
		if len(vector) != dim {
			return 0, fmt.Errorf("fasthnsw: vector %d has dimension %d, want %d", i, len(vector), dim)
		}
	}
	return dim, nil
}

// validateVector checks one public query or vector against a configured
// dimension. A zero configured dimension means the caller has not fixed a
// dimension yet.
func validateVector(vector []float32, configuredDim int, name string) error {
	if len(vector) == 0 {
		return fmt.Errorf("fasthnsw: %s vector must not be empty", name)
	}
	if configuredDim > 0 && len(vector) != configuredDim {
		return fmt.Errorf("fasthnsw: %s vector has dimension %d, want %d", name, len(vector), configuredDim)
	}
	return nil
}

// vectorAt returns a view of one vector in flat storage. Callers must pass a
// valid id; this helper is kept small for hot distance loops.
func vectorAt(vectors []float32, dim int, id int) []float32 {
	start := id * dim
	return vectors[start : start+dim]
}
