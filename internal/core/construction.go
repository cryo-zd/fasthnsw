package core

// buildSearchableGraph constructs all HNSW layers for the vectors already
// owned by idx. Following FastHNSW, every node's maximum layer is assigned
// first, construction data is relabeled by descending layer, and layer i is
// built over the complete prefix D_i = {u | level(u) >= i}.
func (idx *Index) buildSearchableGraph() error {
	levels := assignLevels(idx.count, idx.cfg.M, idx.cfg.Seed)
	maxLayer := maxAssignedLayer(levels)
	layout := buildConstructionLayout(levels, maxLayer)
	constructionVectors := copyLayoutVectors(layout.labels, idx.vectors, idx.dim)
	entryPoint := selectEntryPointFromLayout(layout, maxLayer, idx.cfg.Seed)

	layers := make([][][]int, maxLayer+1)
	for layer := maxLayer; layer >= 0; layer-- {
		labels := layout.labels[:layout.layerCounts[layer]]
		layerVectors := constructionVectors[:len(labels)*idx.dim]
		localAdjacency, err := buildHNSWLayer(
			layer,
			labels,
			layerVectors,
			idx.dim,
			idx.cfg,
			layerMaxDegree(idx.cfg, layer),
		)
		if err != nil {
			return err
		}
		layers[layer] = mapLayerAdjacencyToGlobal(localAdjacency, labels, idx.count)
	}

	idx.levels = levels
	idx.layers = layers
	idx.entryPoint = entryPoint
	idx.maxLayer = maxLayer
	idx.graphReady = true
	return nil
}
