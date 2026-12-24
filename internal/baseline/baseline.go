// Package baseline builds a standard incremental HNSW index for internal
// benchmark comparisons against FastHNSW. It depends only on the public
// fasthnsw API (New + AddVector), keeping benchmark baselines out of core.
package baseline

import (
	"fmt"

	"github.com/cryo-zd/fasthnsw"
)

// Build inserts vectors one at a time through Index.AddVector, which runs the
// standard incremental HNSW insertion procedure.
func Build(cfg fasthnsw.Config, vectors [][]float32) (*fasthnsw.Index, error) {
	cfg = comparableConfig(cfg)
	idx, err := fasthnsw.New(cfg)
	if err != nil {
		return nil, err
	}
	if len(vectors) == 0 {
		return nil, fmt.Errorf("baseline: vectors must not be empty")
	}
	for _, vector := range vectors {
		if _, err := idx.AddVector(vector); err != nil {
			return nil, err
		}
	}
	return idx, nil
}

// comparableConfig clears FastHNSW-specific candidate settings that would
// otherwise reject a valid standard HNSW construction config.
func comparableConfig(cfg fasthnsw.Config) fasthnsw.Config {
	constructionL := cfg.ConstructionL
	if constructionL == 0 {
		constructionL = cfg.EfConstruction
	}
	if constructionL > 0 && cfg.CandidateK > constructionL {
		cfg.CandidateK = constructionL
	}
	return cfg
}
