package core

import "errors"

// ErrIndexNotBuilt is returned by Search when an index has vectors but no
// searchable graph metadata yet.
var ErrIndexNotBuilt = errors.New("fasthnsw: index is not built")
