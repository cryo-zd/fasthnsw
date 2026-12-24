package core

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
)

const (
	persistenceVersion = uint32(1)

	maxPersistedCount        = 1<<31 - 1
	maxPersistedDimension    = 1 << 20
	maxPersistedVectorValues = 1 << 30
	maxPersistedLayers       = 1024
	maxPersistedDegree       = 1 << 20
)

var (
	persistenceMagic = [...]byte{'F', 'H', 'N', 'S', 'W', 'I', 'D', 'X'}
	persistenceOrder = binary.LittleEndian
)

func writeConfig(w io.Writer, cfg Config) error {
	values := []uint32{
		uint32(cfg.M),
		uint32(cfg.EfConstruction),
		uint32(cfg.K0),
		uint32(cfg.CandidateK),
		uint32(cfg.ConstructionL),
	}
	for _, value := range values {
		if err := writeUint32(w, value); err != nil {
			return err
		}
	}
	if err := writeUint64(w, math.Float64bits(cfg.Alpha)); err != nil {
		return err
	}
	if err := writeUint32(w, uint32(cfg.Iterations)); err != nil {
		return err
	}
	if err := writeInt64(w, cfg.Seed); err != nil {
		return err
	}
	if err := writeUint32(w, uint32(cfg.Workers)); err != nil {
		return err
	}
	if err := writeUint64(w, math.Float64bits(cfg.CandidateRecall)); err != nil {
		return err
	}
	return writeUint32(w, uint32(cfg.CandidateControls))
}

func readConfig(r io.Reader, metric Metric, dim int) (Config, error) {
	m, err := readRequiredInt(r, "M", maxPersistedDegree)
	if err != nil {
		return Config{}, err
	}
	efConstruction, err := readRequiredInt(r, "EfConstruction", maxPersistedDegree)
	if err != nil {
		return Config{}, err
	}
	k0, err := readRequiredInt(r, "K0", maxPersistedDegree)
	if err != nil {
		return Config{}, err
	}
	candidateK, err := readRequiredInt(r, "CandidateK", maxPersistedDegree)
	if err != nil {
		return Config{}, err
	}
	constructionL, err := readRequiredInt(r, "ConstructionL", maxPersistedDegree)
	if err != nil {
		return Config{}, err
	}
	alphaBits, err := readUint64(r)
	if err != nil {
		return Config{}, fmt.Errorf("fasthnsw: read Alpha: %w", err)
	}
	alpha := math.Float64frombits(alphaBits)
	if alpha == 0 {
		return Config{}, fmt.Errorf("fasthnsw: Alpha must be present in persisted config")
	}
	iterations, err := readRequiredInt(r, "Iterations", maxPersistedDegree)
	if err != nil {
		return Config{}, err
	}
	seed, err := readInt64(r)
	if err != nil {
		return Config{}, fmt.Errorf("fasthnsw: read Seed: %w", err)
	}
	if seed == 0 {
		return Config{}, fmt.Errorf("fasthnsw: Seed must be present in persisted config")
	}
	workers, err := readRequiredInt(r, "Workers", maxPersistedDegree)
	if err != nil {
		return Config{}, err
	}
	candidateRecallBits, err := readUint64(r)
	if err != nil {
		return Config{}, fmt.Errorf("fasthnsw: read CandidateRecall: %w", err)
	}
	candidateRecall := math.Float64frombits(candidateRecallBits)
	if candidateRecall == 0 {
		return Config{}, fmt.Errorf("fasthnsw: CandidateRecall must be present in persisted config")
	}
	candidateControls, err := readRequiredInt(r, "CandidateControls", maxPersistedDegree)
	if err != nil {
		return Config{}, err
	}

	cfg, err := normalizeConfig(Config{
		Metric:            metric,
		Dim:               dim,
		M:                 m,
		EfConstruction:    efConstruction,
		K0:                k0,
		CandidateK:        candidateK,
		ConstructionL:     constructionL,
		Alpha:             alpha,
		Iterations:        iterations,
		Seed:              seed,
		Workers:           workers,
		CandidateRecall:   candidateRecall,
		CandidateControls: candidateControls,
	})
	if err != nil {
		return Config{}, fmt.Errorf("fasthnsw: invalid persisted config: %w", err)
	}
	return cfg, nil
}

func readRequiredInt(r io.Reader, name string, max int) (int, error) {
	value, err := readUint32(r)
	if err != nil {
		return 0, fmt.Errorf("fasthnsw: read %s: %w", name, err)
	}
	return persistedPositiveInt(value, name, max)
}

func checkedVectorValueCount(count int, dim int) (int, error) {
	if count <= 0 || dim <= 0 {
		return 0, fmt.Errorf("fasthnsw: count and dimension must be positive")
	}
	if count > maxPersistedVectorValues/dim {
		return 0, fmt.Errorf("fasthnsw: vector storage %dx%d exceeds persistence limit", count, dim)
	}
	return count * dim, nil
}

func persistedPositiveInt(value uint32, name string, max int) (int, error) {
	if value == 0 {
		return 0, fmt.Errorf("fasthnsw: %s must be positive", name)
	}
	return persistedNonNegativeInt(value, name, max)
}

func persistedNonNegativeInt(value uint32, name string, max int) (int, error) {
	if value > uint32(max) {
		return 0, fmt.Errorf("fasthnsw: %s %d exceeds limit %d", name, value, max)
	}
	return int(value), nil
}

func writeUint32(w io.Writer, value uint32) error {
	var buf [4]byte
	persistenceOrder.PutUint32(buf[:], value)
	return writeFull(w, buf[:])
}

func readUint32(r io.Reader) (uint32, error) {
	var buf [4]byte
	if err := readFull(r, buf[:]); err != nil {
		return 0, err
	}
	return persistenceOrder.Uint32(buf[:]), nil
}

func writeInt32(w io.Writer, value int32) error {
	return writeUint32(w, uint32(value))
}

func readInt32(r io.Reader) (int32, error) {
	value, err := readUint32(r)
	return int32(value), err
}

func writeUint64(w io.Writer, value uint64) error {
	var buf [8]byte
	persistenceOrder.PutUint64(buf[:], value)
	return writeFull(w, buf[:])
}

func readUint64(r io.Reader) (uint64, error) {
	var buf [8]byte
	if err := readFull(r, buf[:]); err != nil {
		return 0, err
	}
	return persistenceOrder.Uint64(buf[:]), nil
}

func writeInt64(w io.Writer, value int64) error {
	return writeUint64(w, uint64(value))
}

func readInt64(r io.Reader) (int64, error) {
	value, err := readUint64(r)
	return int64(value), err
}

func writeFull(w io.Writer, data []byte) error {
	for len(data) > 0 {
		written, err := w.Write(data)
		if err != nil {
			return err
		}
		if written == 0 {
			return io.ErrShortWrite
		}
		data = data[written:]
	}
	return nil
}

func readFull(r io.Reader, data []byte) error {
	_, err := io.ReadFull(r, data)
	return err
}
