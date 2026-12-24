package core

import "sync"

// effectiveWorkerCount clamps a requested worker count to the available
// node-local work. Hot-path helpers treat non-positive values as sequential;
// normalizeConfig is the boundary that expands zero to the package default.
func effectiveWorkerCount(workers int, count int) int {
	if workers <= 1 || count <= 1 {
		return 1
	}
	return min(workers, count)
}

// parallelForNodes runs fn over node ids [0, count) using deterministic
// contiguous partitions. Worker i receives [i*count/workerCount,
// (i+1)*count/workerCount), so every node id is visited exactly once and the
// partition boundaries do not depend on scheduling. Callers must ensure fn
// writes only node-local output or worker-local scratch.
func parallelForNodes(count int, workers int, fn func(workerID int, nodeID int)) {
	workerCount := effectiveWorkerCount(workers, count)
	if workerCount == 1 {
		for nodeID := range count {
			fn(0, nodeID)
		}
		return
	}

	var wg sync.WaitGroup
	for workerID := range workerCount {
		start := workerID * count / workerCount
		end := (workerID + 1) * count / workerCount
		wg.Go(func() {
			for nodeID := start; nodeID < end; nodeID++ {
				fn(workerID, nodeID)
			}
		})
	}
	wg.Wait()
}

// parallelForNodesErr is the fallible variant of parallelForNodes. Errors are
// collected per node and returned in node-id order after all workers finish so
// callers observe the same error regardless of worker scheduling.
func parallelForNodesErr(count int, workers int, fn func(workerID int, nodeID int) error) error {
	workerCount := effectiveWorkerCount(workers, count)
	if workerCount == 1 {
		for nodeID := range count {
			if err := fn(0, nodeID); err != nil {
				return err
			}
		}
		return nil
	}

	errs := make([]error, count)
	var wg sync.WaitGroup
	for workerID := range workerCount {
		start := workerID * count / workerCount
		end := (workerID + 1) * count / workerCount
		wg.Go(func() {
			for nodeID := start; nodeID < end; nodeID++ {
				if err := fn(workerID, nodeID); err != nil {
					errs[nodeID] = err
				}
			}
		})
	}
	wg.Wait()

	for nodeID := range count {
		if errs[nodeID] != nil {
			return errs[nodeID]
		}
	}
	return nil
}
