// GPU dense GEMV kernels per present format (DESIGN-v2b 2.3). Owners: S3a, S3b.
// Built in ntransformer_q4x_precise (no fast math).

#include "gemv.h"
#include "vecdot_q.cuh"
#include "vecdot_iq.cuh"
